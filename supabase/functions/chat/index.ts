/// <reference types="deno.ns" />

import { createClient } from '@supabase/supabase-js';
import { StreamingTextResponse } from 'ai';
import { codeBlock } from 'common-tags';
import { Database } from '../_lib/database.ts';

const supabaseUrl = Deno.env.get('SUPABASE_URL');
const supabaseAnonKey = Deno.env.get('SUPABASE_ANON_KEY');
const ollamaUrl =
  Deno.env.get('OLLAMA_URL') ||
  'http://host.docker.internal:11434/v1/chat/completions';
const ollamaApiKey = Deno.env.get('OLLAMA_API_KEY') || 'ollama';
const ollamaModel = Deno.env.get('OLLAMA_MODEL') || 'llama3.2:latest';

export const corsHeaders = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
  'Access-Control-Allow-Headers':
    'authorization, x-client-info, apikey, content-type',
};

const jsonHeaders = {
  'Content-Type': 'application/json',
  ...corsHeaders,
};

function extractTextFromResponse(payload: any) {
  const choice = payload?.choices?.[0];

  if (!choice) {
    return '';
  }

  if (typeof choice.text === 'string') {
    return choice.text;
  }

  if (choice?.message?.content) {
    if (typeof choice.message.content === 'string') {
      return choice.message.content;
    }
    if (Array.isArray(choice.message.content)) {
      return choice.message.content
        .map((item: any) => item?.text ?? (typeof item === 'string' ? item : ''))
        .join('');
    }
  }

  if (Array.isArray(choice?.message?.content)) {
    return choice.message.content
      .map((item: any) => item?.text ?? (typeof item === 'string' ? item : ''))
      .join('');
  }

  if (Array.isArray(payload?.output)) {
    return payload.output
      .map((output: any) =>
        Array.isArray(output.content)
          ? output.content.map((item: any) => item?.text ?? '').join('')
          : ''
      )
      .join('');
  }

  return '';
}

Deno.serve(async (req) => {
  try {
    if (req.method === 'OPTIONS') {
      return new Response('ok', { headers: corsHeaders });
    }

    if (!supabaseUrl || !supabaseAnonKey) {
      return new Response(
        JSON.stringify({
          error: 'Missing Supabase environment variables.',
        }),
        {
          status: 500,
          headers: jsonHeaders,
        }
      );
    }

    const authorization = req.headers.get('Authorization');
    if (!authorization) {
      return new Response(
        JSON.stringify({
          error: 'No authorization header passed.',
        }),
        {
          status: 401,
          headers: jsonHeaders,
        }
      );
    }

    const supabase = createClient<Database>(supabaseUrl, supabaseAnonKey, {
      global: {
        headers: {
          authorization,
        },
      },
      auth: {
        persistSession: false,
      },
    });

    const body = await req.json();
    const { messages, embedding: rawEmbedding } = body;

    if (!Array.isArray(messages)) {
      return new Response(
        JSON.stringify({
          error: 'Missing or invalid messages array.',
          receivedMessages: messages,
        }),
        {
          status: 400,
          headers: jsonHeaders,
        }
      );
    }

    let embedding = rawEmbedding;
    if (typeof rawEmbedding === 'string') {
      try {
        embedding = JSON.parse(rawEmbedding);
      } catch (error) {
        return new Response(
          JSON.stringify({
            error: 'Invalid embedding JSON.',
            details: error?.message ?? String(error),
          }),
          {
            status: 400,
            headers: jsonHeaders,
          }
        );
      }
    }

    if (!Array.isArray(embedding) || embedding.length === 0) {
      return new Response(
        JSON.stringify({
          error: 'Invalid embedding payload. Expected a non-empty array.',
          receivedType: typeof embedding,
        }),
        {
          status: 400,
          headers: jsonHeaders,
        }
      );
    }

    const { data: documents, error: matchError } = await supabase
      .rpc('match_document_sections', {
        embedding,
        match_threshold: 0.8,
      })
      .select('content')
      .limit(5);

    if (matchError) {
      console.error('match_document_sections error', matchError);
      return new Response(
        JSON.stringify({
          error: 'Error running match_document_sections.',
          details: matchError.message,
        }),
        {
          status: 500,
          headers: jsonHeaders,
        }
      );
    }

    const injectedDocs =
      documents && documents.length > 0
        ? documents.map(({ content }) => content).join('\n\n')
        : 'No documents found.';

    const llmMessages = [
      {
        role: 'system',
        content: codeBlock`
          You're an AI assistant who answers questions about documents.

          You're a chat bot, so keep your replies succinct.

          You're only allowed to use the documents below to answer the question.

          If the question isn't related to these documents, say:
          "Sorry, I couldn't find any information on that."

          If the information isn't available in the below documents, say:
          "Sorry, I couldn't find any information on that."

          Do not go off topic.

          Documents:
          ${injectedDocs}
        `,
      },
      ...messages.map((message: { role: string; content: string }) => ({
        role:
          message.role === 'assistant'
            ? 'assistant'
            : message.role === 'system'
            ? 'system'
            : 'user',
        content: message.content,
      })),
    ];

    const ollamaResponse = await fetch(ollamaUrl, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${ollamaApiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model: ollamaModel,
        messages: llmMessages,
        max_tokens: 1024,
        temperature: 0,
        stream: false,
      }),
    });

    if (!ollamaResponse.ok) {
      const responseText = await ollamaResponse.text();
      console.error('Ollama request failed', ollamaResponse.status, responseText);
      return new Response(
        JSON.stringify({
          error: 'Ollama request failed.',
          status: ollamaResponse.status,
          details: responseText,
          url: ollamaUrl,
        }),
        {
          status: 500,
          headers: jsonHeaders,
        }
      );
    }

    const ollamaJson = await ollamaResponse.json();
    const completionText = extractTextFromResponse(ollamaJson);

    if (!completionText) {
      console.error('Ollama returned no completion', ollamaJson);
      return new Response(
        JSON.stringify({
          error: 'Ollama returned an empty response.',
          details: ollamaJson,
        }),
        {
          status: 500,
          headers: jsonHeaders,
        }
      );
    }

    const stream = new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(completionText));
        controller.close();
      },
    });

    return new StreamingTextResponse(stream, { headers: corsHeaders });
  } catch (error) {
    console.error('Unhandled chat function error', error);
    return new Response(
      JSON.stringify({
        error: 'Internal server error in chat function.',
        details: error?.message ?? String(error),
      }),
      {
        status: 500,
        headers: jsonHeaders,
      }
    );
  }
});
