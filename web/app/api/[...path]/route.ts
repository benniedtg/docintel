import type { NextRequest } from "next/server";

// Server-side proxy to the Lexer Studio API. The API key stays on the server; the browser never sees it.
const API_URL = process.env.LEXER_STUDIO_API_URL ?? "http://127.0.0.1:8000";
const API_KEY = process.env.LEXER_STUDIO_API_KEY;

async function proxy(request: NextRequest, ctx: RouteContext<"/api/[...path]">) {
  const { path } = await ctx.params;
  if (path[0] !== "v1") {
    return Response.json({ error: { code: "not_found", message: "Unknown API route." } }, { status: 404 });
  }
  if (!API_KEY) {
    return Response.json(
      { error: { code: "unauthorized", message: "LEXER_STUDIO_API_KEY is not set for Studio." } },
      { status: 500 },
    );
  }

  const headers: Record<string, string> = { Authorization: `Bearer ${API_KEY}` };
  const contentType = request.headers.get("content-type");
  if (contentType) headers["content-type"] = contentType;
  const idempotencyKey = request.headers.get("idempotency-key");
  if (idempotencyKey) headers["idempotency-key"] = idempotencyKey;

  const hasBody = request.method === "POST" || request.method === "PATCH";
  const upstream = await fetch(`${API_URL}/${path.join("/")}${request.nextUrl.search}`, {
    method: request.method,
    headers,
    body: hasBody ? request.body : undefined,
    // Required by Node's fetch to stream a request body (uploads).
    ...(hasBody ? { duplex: "half" } : {}),
    cache: "no-store",
  } as RequestInit);

  const passHeaders = new Headers();
  for (const name of ["content-type", "content-disposition", "content-length", "cache-control"]) {
    const value = upstream.headers.get(name);
    if (value) passHeaders.set(name, value);
  }
  return new Response(upstream.body, { status: upstream.status, headers: passHeaders });
}

export { proxy as DELETE, proxy as GET, proxy as PATCH, proxy as POST };
