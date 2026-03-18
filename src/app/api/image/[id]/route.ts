import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function requireEnv(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`Missing required environment variable: ${name}`);
  }
  return value;
}

function hexToBuffer(raw: string): Buffer {
  const hex = raw.startsWith("\\x") ? raw.slice(2) : raw;
  const once = Buffer.from(hex, "hex");

  if (once.length >= 4 && once.length % 2 === 0) {
    const twice = Buffer.from(once.toString("latin1"), "hex");
    if (
      twice.length >= 4 &&
      (
        (twice[0] === 0xff && twice[1] === 0xd8) ||
        (twice[0] === 0x89 && twice[1] === 0x50) ||
        (twice[0] === 0x52 && twice[1] === 0x49)
      )
    ) {
      return twice;
    }
  }

  return once;
}

function detectMimeType(buf: Buffer): string {
  if (buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) return "image/jpeg";
  if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) return "image/png";
  if (buf[0] === 0x52 && buf[1] === 0x49 && buf[2] === 0x46 && buf[3] === 0x46) return "image/webp";
  return "image/jpeg";
}

export async function GET(
  _request: NextRequest,
  { params }: { params: Promise<{ id: string }> },
) {
  const { id } = await params;

  if (!UUID_RE.test(id)) {
    return NextResponse.json({ error: "Invalid id" }, { status: 400 });
  }

  const supabaseUrl = requireEnv("SUPABASE_URL");
  const serviceRoleKey = requireEnv("SUPABASE_SERVICE_ROLE_KEY");

  const url = `${supabaseUrl}/rest/v1/multimodal_embeddings?id=eq.${id}&select=thumbnail,content_type&limit=1`;
  const response = await fetch(url, {
    headers: {
      apikey: serviceRoleKey,
      Authorization: `Bearer ${serviceRoleKey}`,
    },
    cache: "no-store",
  });

  if (!response.ok) {
    return NextResponse.json({ error: "DB error" }, { status: 502 });
  }

  const rows = (await response.json()) as Array<{
    thumbnail?: string | null;
    content_type?: string | null;
  }>;

  const row = rows?.[0];
  if (!row || row.content_type !== "image" || !row.thumbnail) {
    return NextResponse.json({ error: "Not found" }, { status: 404 });
  }

  const imageBuffer = hexToBuffer(row.thumbnail);
  const mimeType = detectMimeType(imageBuffer);

  return new NextResponse(new Uint8Array(imageBuffer), {
    status: 200,
    headers: {
      "Content-Type": mimeType,
      "Cache-Control": "public, max-age=86400, immutable",
      "Content-Length": String(imageBuffer.byteLength),
    },
  });
}
