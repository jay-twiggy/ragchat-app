import { NextRequest, NextResponse } from "next/server";
import {
  runRagChat,
  type ChatHistoryMessage,
  type SupportedLang,
} from "@/lib/rag/chat";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_MESSAGE_LENGTH = 2000;
const MAX_HISTORY_ITEMS = 12;

const RATE_LIMIT_WINDOW_MS = Number(
  process.env.CHAT_RATE_LIMIT_WINDOW_MS ?? "60000",
);
const RATE_LIMIT_MAX_REQUESTS = Number(
  process.env.CHAT_RATE_LIMIT_MAX_REQUESTS ?? "20",
);

const rateBuckets = new Map<string, { count: number; windowStartedAt: number }>();

function getLanguage(value: unknown): SupportedLang {
  return value === "en" ? "en" : "ko";
}

function getUiLanguage(body: unknown): SupportedLang {
  if (typeof body !== "object" || body === null) {
    return "ko";
  }

  const candidate = (body as { uiLang?: unknown; lang?: unknown }).uiLang
    ?? (body as { uiLang?: unknown; lang?: unknown }).lang;
  return getLanguage(candidate);
}

function normalizeText(value: unknown) {
  if (typeof value !== "string") {
    return "";
  }

  return value.trim();
}

function sanitizeHistory(input: unknown): ChatHistoryMessage[] {
  if (!Array.isArray(input)) {
    return [];
  }

  const history: ChatHistoryMessage[] = [];
  for (const item of input.slice(-MAX_HISTORY_ITEMS)) {
    if (typeof item !== "object" || item === null) {
      continue;
    }

    const roleRaw = (item as { role?: unknown }).role;
    const contentRaw = (item as { content?: unknown }).content;
    const role = roleRaw === "assistant" ? "assistant" : roleRaw === "user" ? "user" : null;
    const content = normalizeText(contentRaw);

    if (!role || !content) {
      continue;
    }

    history.push({ role, content: content.slice(0, MAX_MESSAGE_LENGTH) });
  }

  return history;
}

function getClientKey(request: NextRequest) {
  const forwardedFor = request.headers.get("x-forwarded-for");
  if (forwardedFor) {
    const first = forwardedFor.split(",")[0]?.trim();
    if (first) {
      return first;
    }
  }

  return "unknown";
}

function isRateLimited(clientKey: string) {
  if (!Number.isFinite(RATE_LIMIT_WINDOW_MS) || !Number.isFinite(RATE_LIMIT_MAX_REQUESTS)) {
    return false;
  }

  const now = Date.now();
  const bucket = rateBuckets.get(clientKey);

  if (!bucket || now - bucket.windowStartedAt > RATE_LIMIT_WINDOW_MS) {
    rateBuckets.set(clientKey, { count: 1, windowStartedAt: now });
    return false;
  }

  if (bucket.count >= RATE_LIMIT_MAX_REQUESTS) {
    return true;
  }

  bucket.count += 1;

  if (rateBuckets.size > 10_000) {
    for (const [key, value] of rateBuckets.entries()) {
      if (now - value.windowStartedAt > RATE_LIMIT_WINDOW_MS) {
        rateBuckets.delete(key);
      }
    }
  }

  return false;
}

function getLocalizedError(uiLang: SupportedLang) {
  return uiLang === "ko"
    ? "요청을 처리하는 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
    : "An error occurred while processing your request. Please try again shortly.";
}

async function pdfExistsInStorage(fileName: string): Promise<boolean> {
  const supabaseUrl = process.env.SUPABASE_URL;
  const serviceRoleKey = process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!supabaseUrl || !serviceRoleKey) return false;

  const bucket = process.env.SUPABASE_PDF_BUCKET ?? "documents";
  const url = `${supabaseUrl}/storage/v1/object/authenticated/${bucket}/${encodeURIComponent(fileName)}`;
  try {
    const response = await fetch(url, {
      method: "HEAD",
      headers: {
        apikey: serviceRoleKey,
        Authorization: `Bearer ${serviceRoleKey}`,
      },
      cache: "no-store",
    });
    return response.ok;
  } catch {
    return false;
  }
}

export async function POST(request: NextRequest) {
  const clientKey = getClientKey(request);
  if (isRateLimited(clientKey)) {
    return NextResponse.json(
      { error: "Too many requests. Please wait a moment before sending another message." },
      { status: 429 },
    );
  }

  let body: unknown;
  try {
    body = (await request.json()) as unknown;
  } catch {
    return NextResponse.json({ error: "Invalid JSON body." }, { status: 400 });
  }

  const message = normalizeText((body as { message?: unknown })?.message);
  const uiLang = getUiLanguage(body);
  const history = sanitizeHistory((body as { history?: unknown })?.history);

  if (!message) {
    return NextResponse.json({ error: "Message is required." }, { status: 400 });
  }

  if (message.length > MAX_MESSAGE_LENGTH) {
    return NextResponse.json(
      { error: `Message is too long. Max ${MAX_MESSAGE_LENGTH} characters.` },
      { status: 400 },
    );
  }

  try {
    const result = await runRagChat({ message, history, uiLang });

    const pdfCitations = result.citations.filter((c) => c.contentType !== "image" && c.source?.endsWith(".pdf"));
    let filteredCitations = result.citations;
    if (pdfCitations.length > 0) {
      const checks = await Promise.all(
        pdfCitations.map(async (c) => {
          const fileName = c.source.split(/[/\\]/).pop() ?? "";
          const exists = await pdfExistsInStorage(fileName);
          return { chunkId: c.chunkId, exists };
        }),
      );
      const missingIds = new Set(checks.filter((c) => !c.exists).map((c) => c.chunkId));
      if (missingIds.size > 0) {
        filteredCitations = result.citations.filter((c) => !missingIds.has(c.chunkId));
      }
    }

    return NextResponse.json({ ...result, citations: filteredCitations });
  } catch (error) {
    console.error("[chat-api] failed to process chat request", error);
    return NextResponse.json(
      { error: getLocalizedError(uiLang) },
      { status: 500 },
    );
  }
}
