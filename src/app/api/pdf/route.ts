import { NextRequest, NextResponse } from "next/server";
import path from "node:path";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const STORAGE_BUCKET = process.env.SUPABASE_PDF_BUCKET ?? "documents";

function requireEnv(name: string): string {
  const value = process.env[name];
  if (!value) {
    throw new Error(`Missing required environment variable: ${name}`);
  }
  return value;
}

export async function GET(request: NextRequest) {
  const fileName = request.nextUrl.searchParams.get("file");
  if (!fileName) {
    return NextResponse.json({ error: "Missing file parameter" }, { status: 400 });
  }

  const safeName = path.basename(fileName);
  if (!safeName.toLowerCase().endsWith(".pdf")) {
    return NextResponse.json({ error: "Only PDF files are allowed" }, { status: 400 });
  }

  const supabaseUrl = requireEnv("SUPABASE_URL");
  const serviceRoleKey = requireEnv("SUPABASE_SERVICE_ROLE_KEY");

  const storageUrl = `${supabaseUrl}/storage/v1/object/authenticated/${STORAGE_BUCKET}/${encodeURIComponent(safeName)}`;
  const storageResponse = await fetch(storageUrl, {
    headers: {
      apikey: serviceRoleKey,
      Authorization: `Bearer ${serviceRoleKey}`,
    },
    cache: "no-store",
  });

  if (!storageResponse.ok) {
    return NextResponse.json({ error: "File not found" }, { status: 404 });
  }

  const fileBuffer = Buffer.from(await storageResponse.arrayBuffer());

  return new NextResponse(new Uint8Array(fileBuffer), {
    status: 200,
    headers: {
      "Content-Type": "application/pdf",
      "Content-Disposition": `inline; filename*=UTF-8''${encodeURIComponent(safeName)}`,
      "Content-Length": String(fileBuffer.byteLength),
      "Cache-Control": "public, max-age=3600",
    },
  });
}
