type SupportedLang = "ko" | "en";
type QueryLanguage = "ko" | "en" | "other";

type ChatHistoryMessage = {
  role: "user" | "assistant";
  content: string;
};

type RetrievedChunk = {
  chunkId: string;
  documentId: string;
  source: string;
  title: string | null;
  content: string;
  similarity: number;
  contentType: "text" | "image";
};

type Citation = {
  chunkId: string;
  source: string;
  title: string | null;
  similarity: number;
  contentType: "text" | "image";
};

type ChatResult = {
  answer: string;
  citations: Citation[];
  usedFallback: boolean;
};

const OPENAI_API_BASE_URL = "https://api.openai.com/v1";
const GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta";
const CHAT_MODEL = process.env.OPENAI_CHAT_MODEL ?? "gpt-4.1-mini";
const GEMINI_EMBEDDING_MODEL =
  process.env.GEMINI_EMBEDDING_MODEL ?? "models/gemini-embedding-exp-03-07";
const SUPABASE_MULTIMODAL_MATCH_RPC =
  process.env.SUPABASE_MULTIMODAL_MATCH_RPC ?? "match_multimodal_embeddings";

const DEFAULT_TOP_K = clampNumber(
  Number(process.env.RAG_TOP_K ?? "6"),
  1,
  20,
  6,
);
const DEFAULT_MIN_SIMILARITY = clampNumber(
  Number(process.env.RAG_MIN_SIMILARITY ?? "0.72"),
  0,
  1,
  0.72,
);

const SYSTEM_PROMPT = [
  "You are a RAG chatbot.",
  "Answer strictly from the provided retrieved context chunks.",
  "Do not guess when the context is insufficient.",
  "Keep the answer concise and practical.",
  "Do not output citation tokens, source labels, or references sections.",
].join(" ");

const FALLBACK_ANSWERS: Record<SupportedLang, string> = {
  ko: "현재 지식베이스에서 해당 내용을 확인하지 못했습니다. 질문을 조금 더 구체적으로 작성해 주세요.",
  en: "I could not verify that in the current knowledge base. Please ask with more specific details.",
};

function clampNumber(
  value: number,
  min: number,
  max: number,
  fallback: number,
) {
  if (Number.isNaN(value)) {
    return fallback;
  }

  return Math.max(min, Math.min(max, value));
}

function requireEnv(name: string) {
  const value = process.env[name];
  if (!value) {
    throw new Error(`Missing required environment variable: ${name}`);
  }

  return value;
}

function normalizeText(value: unknown) {
  if (typeof value !== "string") {
    return "";
  }

  return value.trim();
}

function detectQueryLanguage(message: string): QueryLanguage {
  if (/[\u3131-\u318e\uac00-\ud7a3]/i.test(message)) {
    return "ko";
  }

  if (/[A-Za-z]/.test(message)) {
    return "en";
  }

  return "other";
}

function stripInlineCitations(text: string) {
  return text
    .replace(/\[[^\]\n|]{1,120}\|[^\]\n]{1,120}\]/g, "")
    .replace(/(?:^|\n)\s*(?:source|sources|citation|citations|references?)\s*[:：].*$/gim, "")
    .replace(/(?:^|\n)\s*(?:출처|참고문헌)\s*[:：].*$/gm, "")
    .replace(/\s{2,}/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function getFallbackAnswer({
  queryLanguage,
  uiLang,
}: {
  queryLanguage: QueryLanguage;
  uiLang: SupportedLang;
}) {
  if (queryLanguage === "ko" || uiLang === "ko") {
    return FALLBACK_ANSWERS.ko;
  }

  return FALLBACK_ANSWERS.en;
}

function getResponseLanguageInstruction(queryLanguage: QueryLanguage) {
  if (queryLanguage === "ko") {
    return "Respond in Korean.";
  }

  if (queryLanguage === "en") {
    return "Respond in English.";
  }

  return "Respond in the same language as the user's latest question.";
}

function toVectorLiteral(embedding: number[]) {
  return `[${embedding.join(",")}]`;
}

type GeminiEmbeddingResponse = {
  embedding?: { values?: number[] };
  error?: { message?: string };
};

async function createGeminiEmbedding(input: string): Promise<number[]> {
  const apiKey = requireEnv("GOOGLE_API_KEY");

  const modelPath = GEMINI_EMBEDDING_MODEL.startsWith("models/")
    ? GEMINI_EMBEDDING_MODEL
    : `models/${GEMINI_EMBEDDING_MODEL}`;

  const response = await fetch(
    `${GEMINI_API_BASE_URL}/${modelPath}:embedContent?key=${apiKey}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: modelPath,
        content: { parts: [{ text: input }] },
      }),
      cache: "no-store",
    },
  );

  const payload = (await response.json()) as GeminiEmbeddingResponse;
  if (!response.ok) {
    throw new Error(
      payload.error?.message ?? "Failed to create Gemini embedding",
    );
  }

  const values = payload.embedding?.values;
  if (!values || !Array.isArray(values) || values.length === 0) {
    throw new Error("Gemini embedding response is missing values");
  }

  return values;
}

type OpenAIChatResponse = {
  choices?: Array<{
    message?: {
      content?: string | null;
    };
  }>;
  error?: { message?: string };
};

async function generateAnswer({
  message,
  history,
  chunks,
  queryLanguage,
}: {
  message: string;
  history: ChatHistoryMessage[];
  chunks: RetrievedChunk[];
  queryLanguage: QueryLanguage;
}) {
  const apiKey = requireEnv("OPENAI_API_KEY");
  const context = chunks
    .filter((chunk) => chunk.contentType !== "image" && chunk.content)
    .map((chunk, index) => {
      const header = [
        `[#${index + 1}]`,
        `chunk_id=${chunk.chunkId}`,
        `source=${chunk.source}`,
        `similarity=${chunk.similarity.toFixed(3)}`,
      ].join(" ");

      return `${header}\n${chunk.content}`;
    })
    .join("\n\n");

  const userPrompt = [
    "User question:",
    message,
    "",
    "Retrieved context:",
    context,
    "",
    "Rules:",
    "1) Use only the retrieved context.",
    "2) If evidence is missing, clearly say you cannot confirm from current knowledge.",
    "3) Keep the answer concise and practical.",
    `4) ${getResponseLanguageInstruction(queryLanguage)}`,
    "5) Do not output citation tokens, source labels, references sections, or [source|chunk_id].",
  ].join("\n");

  const response = await fetch(`${OPENAI_API_BASE_URL}/chat/completions`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: CHAT_MODEL,
      temperature: 0.2,
      messages: [
        {
          role: "system",
          content: SYSTEM_PROMPT,
        },
        ...history.map((item) => ({
          role: item.role,
          content: item.content,
        })),
        {
          role: "user",
          content: userPrompt,
        },
      ],
    }),
    cache: "no-store",
  });

  const payload = (await response.json()) as OpenAIChatResponse;
  if (!response.ok) {
    throw new Error(payload.error?.message ?? "Failed to generate chat answer");
  }

  const answer = normalizeText(payload.choices?.[0]?.message?.content);
  const cleanedAnswer = stripInlineCitations(answer);
  if (!cleanedAnswer) {
    throw new Error("OpenAI chat response is empty");
  }

  return cleanedAnswer;
}

type RawRetrievedChunk = {
  chunk_id?: unknown;
  chunkId?: unknown;
  document_id?: unknown;
  documentId?: unknown;
  source?: unknown;
  title?: unknown;
  content?: unknown;
  content_type?: unknown;
  similarity?: unknown;
};

function normalizeChunk(rawChunk: RawRetrievedChunk): RetrievedChunk | null {
  const chunkId = normalizeText(rawChunk.chunk_id ?? rawChunk.chunkId);
  const documentId = normalizeText(rawChunk.document_id ?? rawChunk.documentId);
  const source = normalizeText(rawChunk.source);
  const title = normalizeText(rawChunk.title) || null;
  const content = normalizeText(rawChunk.content);
  const rawContentType = normalizeText(rawChunk.content_type);
  const contentType: "text" | "image" =
    rawContentType === "image" ? "image" : "text";

  const similarityRaw =
    typeof rawChunk.similarity === "number"
      ? rawChunk.similarity
      : Number(rawChunk.similarity);
  const similarity = Number.isFinite(similarityRaw) ? similarityRaw : 0;

  if (!chunkId || !documentId || !source) {
    return null;
  }

  if (contentType === "text" && !content) {
    return null;
  }

  return {
    chunkId,
    documentId,
    source,
    title,
    content,
    similarity,
    contentType,
  };
}

const IMAGE_MIN_SIMILARITY = clampNumber(
  Number(process.env.RAG_IMAGE_MIN_SIMILARITY ?? "0.35"),
  0,
  1,
  0.1,
);

async function rpcFetch({
  queryEmbedding,
  matchCount,
  minSimilarity,
  filterContentType,
}: {
  queryEmbedding: number[];
  matchCount: number;
  minSimilarity: number;
  filterContentType?: string;
}): Promise<RetrievedChunk[]> {
  const supabaseUrl = requireEnv("SUPABASE_URL");
  const serviceRoleKey = requireEnv("SUPABASE_SERVICE_ROLE_KEY");
  const endpoint = `${supabaseUrl}/rest/v1/rpc/${SUPABASE_MULTIMODAL_MATCH_RPC}`;

  const requestHeaders = {
    apikey: serviceRoleKey,
    Authorization: `Bearer ${serviceRoleKey}`,
    "Content-Type": "application/json",
  };

  const commonBody: Record<string, unknown> = {
    match_count: matchCount,
    min_similarity: minSimilarity,
    ...(filterContentType ? { filter_content_type: filterContentType } : {}),
  };

  const attemptPayloads: unknown[] = [
    { ...commonBody, query_embedding: toVectorLiteral(queryEmbedding) },
    { ...commonBody, query_embedding: queryEmbedding },
  ];

  let payload: unknown = [];
  let lastErrorMessage = "";
  let succeeded = false;

  for (const body of attemptPayloads) {
    const response = await fetch(endpoint, {
      method: "POST",
      headers: requestHeaders,
      body: JSON.stringify(body),
      cache: "no-store",
    });

    payload = (await response.json()) as unknown;
    if (response.ok) {
      succeeded = true;
      break;
    }

    if (payload && typeof payload === "object" && "message" in payload) {
      const message = (payload as { message?: unknown }).message;
      if (typeof message === "string") {
        lastErrorMessage = message;
      }
    }
  }

  if (!succeeded) {
    throw new Error(
      lastErrorMessage
        ? `Failed to retrieve chunks from Supabase: ${lastErrorMessage}`
        : "Failed to retrieve chunks from Supabase",
    );
  }

  if (!Array.isArray(payload)) {
    return [];
  }

  return payload
    .map((rawChunk) => normalizeChunk(rawChunk as RawRetrievedChunk))
    .filter((chunk): chunk is RetrievedChunk => chunk !== null)
    .sort((a, b) => b.similarity - a.similarity);
}

function buildCitations(chunks: RetrievedChunk[]): Citation[] {
  const imageChunks = chunks.filter((c) => c.contentType === "image").slice(0, 3);
  const textChunks = chunks.filter((c) => c.contentType !== "image").slice(0, 7);
  const selected = [...textChunks, ...imageChunks];

  return selected.map((chunk) => ({
    chunkId: chunk.chunkId,
    source: chunk.source,
    title: chunk.title,
    similarity: chunk.similarity,
    contentType: chunk.contentType,
  }));
}

function trimHistory(history: ChatHistoryMessage[]) {
  return history.slice(-8);
}

export async function runRagChat({
  message,
  history,
  uiLang = "ko",
}: {
  message: string;
  history: ChatHistoryMessage[];
  uiLang?: SupportedLang;
}): Promise<ChatResult> {
  const queryLanguage = detectQueryLanguage(message);

  const queryEmbedding = await createGeminiEmbedding(message);

  const [textChunkResults, imageChunkResults] = await Promise.all([
    rpcFetch({ queryEmbedding, matchCount: DEFAULT_TOP_K, minSimilarity: DEFAULT_MIN_SIMILARITY, filterContentType: "text" }),
    rpcFetch({ queryEmbedding, matchCount: 3, minSimilarity: IMAGE_MIN_SIMILARITY, filterContentType: "image" }),
  ]);

  const seen = new Set<string>();
  const chunks: RetrievedChunk[] = [];
  for (const chunk of [...textChunkResults, ...imageChunkResults]) {
    if (!seen.has(chunk.chunkId)) {
      seen.add(chunk.chunkId);
      chunks.push(chunk);
    }
  }

  console.log(`\n[RAG] ─── Retrieved chunks (text=${textChunkResults.length}, image=${imageChunkResults.length}) ───`);
  for (const c of textChunkResults) {
    const file = c.source.split(/[/\\]/).pop() ?? c.source;
    console.log(`  [text ] ${(c.similarity * 100).toFixed(1)}%  ${file}`);
  }
  for (const c of imageChunkResults) {
    const file = c.source.split(/[/\\]/).pop() ?? c.source;
    console.log(`  [image] ${(c.similarity * 100).toFixed(1)}%  ${file}`);
  }
  console.log(`[RAG] ──────────────────────────────────────────────────\n`);

  if (chunks.length === 0) {
    return {
      answer: getFallbackAnswer({ queryLanguage, uiLang }),
      citations: [],
      usedFallback: true,
    };
  }

  const answer = await generateAnswer({
    message,
    history: trimHistory(history),
    chunks,
    queryLanguage,
  });

  return {
    answer,
    citations: buildCitations(chunks),
    usedFallback: false,
  };
}

export type { ChatHistoryMessage, ChatResult, Citation, SupportedLang };
