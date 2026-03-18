"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";

type SupportedLang = "ko" | "en";
type ChatRole = "user" | "assistant";

type Citation = {
    chunkId: string;
    source: string;
    title: string | null;
    similarity: number;
    contentType: "text" | "image";
};

type ChatMessage = {
    id: string;
    role: ChatRole;
    text: string;
    isError?: boolean;
    imageCitations?: Citation[];
    pdfSources?: string[];
};

type ChatApiResponse = {
    answer: string;
    citations?: Citation[];
    usedFallback: boolean;
};

type ChatCopy = {
    title: string;
    welcomeMessage: string;
    placeholder: string;
    sendingLabel: string;
    errorMessage: string;
};

const CHAT_COPY: Record<SupportedLang, ChatCopy> = {
    ko: {
        title: "AI 어시스턴트",
        welcomeMessage: "안녕하세요. 무엇이든 질문해 주세요.",
        placeholder: "메시지를 입력해 주세요...",
        sendingLabel: "답변 작성 중...",
        errorMessage: "요청 처리 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.",
    },
    en: {
        title: "AI Assistant",
        welcomeMessage: "Hello. Feel free to ask me anything.",
        placeholder: "Type your message...",
        sendingLabel: "Generating response...",
        errorMessage: "Something went wrong. Please try again.",
    },
};

function createMessageId() {
    if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
        return crypto.randomUUID();
    }
    return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export interface ChatBotProps {
    /** Default display language. Defaults to "ko". */
    defaultLang?: SupportedLang;
    /** Override the chat title shown in the header. */
    title?: string;
    /** Override the welcome message. */
    welcomeMessage?: string;
    /** CSS class applied to the root container. */
    className?: string;
}

/**
 * Embeddable RAG chatbot component.
 *
 * Usage in a full-page app:
 *   <ChatBot defaultLang="ko" className="h-screen w-screen" />
 *
 * Usage as an embedded widget:
 *   <div style={{ width: 380, height: 560 }}>
 *     <ChatBot defaultLang="en" />
 *   </div>
 */
export default function ChatBot({
    defaultLang = "ko",
    title,
    welcomeMessage,
    className = "",
}: ChatBotProps) {
    const lang = defaultLang;
    const copy = CHAT_COPY[lang];
    const resolvedTitle = title ?? copy.title;
    const resolvedWelcome = welcomeMessage ?? copy.welcomeMessage;

    const [inputValue, setInputValue] = useState("");
    const [isSending, setIsSending] = useState(false);
    const [lightboxSrc, setLightboxSrc] = useState<string | null>(null);
    const [zoom, setZoom] = useState(1);
    const [pan, setPan] = useState({ x: 0, y: 0 });
    const dragRef = useRef<{ startX: number; startY: number; panX: number; panY: number } | null>(null);

    const [messages, setMessages] = useState<ChatMessage[]>([
        { id: createMessageId(), role: "assistant", text: resolvedWelcome },
    ]);

    const messagesContainerRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        const container = messagesContainerRef.current;
        if (!container) return;
        container.scrollTop = container.scrollHeight;
    }, [messages]);

    const openLightbox = useCallback((src: string) => {
        setLightboxSrc(src);
        setZoom(1);
        setPan({ x: 0, y: 0 });
    }, []);

    const closeLightbox = useCallback(() => {
        setLightboxSrc(null);
        setZoom(1);
        setPan({ x: 0, y: 0 });
    }, []);

    const onWheel = useCallback((e: React.WheelEvent) => {
        e.preventDefault();
        e.stopPropagation();
        setZoom((prev) => Math.min(8, Math.max(1, prev - e.deltaY * 0.002)));
    }, []);

    const onMouseDown = useCallback((e: React.MouseEvent) => {
        if (zoom <= 1) return;
        e.preventDefault();
        dragRef.current = { startX: e.clientX, startY: e.clientY, panX: pan.x, panY: pan.y };
    }, [zoom, pan]);

    const onMouseMove = useCallback((e: React.MouseEvent) => {
        if (!dragRef.current) return;
        setPan({
            x: dragRef.current.panX + (e.clientX - dragRef.current.startX),
            y: dragRef.current.panY + (e.clientY - dragRef.current.startY),
        });
    }, []);

    const onMouseUp = useCallback(() => { dragRef.current = null; }, []);

    const sendMessage = async () => {
        const question = inputValue.trim();
        if (!question || isSending) return;

        const userMessage: ChatMessage = { id: createMessageId(), role: "user", text: question };

        const history = [...messages, userMessage]
            .filter((m) => m.role === "user" || m.role === "assistant")
            .slice(-10)
            .map((m) => ({ role: m.role, content: m.text }));

        setMessages((cur) => [...cur, userMessage]);
        setInputValue("");
        setIsSending(true);

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: question, uiLang: lang, history }),
            });

            const payload = (await response.json()) as Partial<ChatApiResponse> & { error?: string };
            const answerText = payload.answer;

            if (!response.ok || typeof answerText !== "string") {
                throw new Error(payload.error ?? "Failed to send chat request.");
            }

            const citations = payload.citations ?? [];
            const imageCitations = citations.filter((c) => c.contentType === "image");

            const pdfChunkCounts = new Map<string, number>();
            for (const c of citations) {
                if (c.contentType !== "image" && c.source?.endsWith(".pdf")) {
                    const name = c.source.split(/[\\/]/).pop() ?? "";
                    if (name) pdfChunkCounts.set(name, (pdfChunkCounts.get(name) ?? 0) + 1);
                }
            }

            let pdfSources: string[] = [];
            if (pdfChunkCounts.size > 0) {
                const maxCount = Math.max(...pdfChunkCounts.values());
                pdfSources = [...pdfChunkCounts.entries()]
                    .filter(([, count]) => count === maxCount)
                    .map(([name]) => name);
            }

            setMessages((cur) => [
                ...cur,
                {
                    id: createMessageId(),
                    role: "assistant",
                    text: answerText,
                    imageCitations: imageCitations.length > 0 ? imageCitations : undefined,
                    pdfSources: pdfSources.length > 0 ? pdfSources : undefined,
                },
            ]);
        } catch (error) {
            console.error("[chatbot] failed to get response", error);
            setMessages((cur) => [
                ...cur,
                { id: createMessageId(), role: "assistant", text: copy.errorMessage, isError: true },
            ]);
        } finally {
            setIsSending(false);
        }
    };

    return (
        <>
            {/* Lightbox */}
            {lightboxSrc && (
                <div
                    className="fixed inset-0 z-[9999] flex items-center justify-center bg-black/80 backdrop-blur-sm"
                    onClick={closeLightbox}
                    onWheel={onWheel}
                    onMouseDown={onMouseDown}
                    onMouseMove={onMouseMove}
                    onMouseUp={onMouseUp}
                    onMouseLeave={onMouseUp}
                >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                        src={lightboxSrc}
                        alt="확대 이미지"
                        className="rounded-xl object-contain shadow-2xl select-none"
                        style={{
                            maxHeight: zoom <= 1 ? "90vh" : undefined,
                            maxWidth: zoom <= 1 ? "90vw" : undefined,
                            transform: `scale(${zoom}) translate(${pan.x / zoom}px, ${pan.y / zoom}px)`,
                            cursor: zoom > 1 ? "grab" : "zoom-in",
                            transformOrigin: "center center",
                        }}
                        draggable={false}
                        onClick={(e) => e.stopPropagation()}
                    />
                    <button
                        type="button"
                        onClick={closeLightbox}
                        className="absolute right-4 top-4 rounded-full bg-white/10 p-2 text-white hover:bg-white/20"
                        aria-label="닫기"
                    >
                        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" className="h-5 w-5">
                            <path fillRule="evenodd" d="M5.47 5.47a.75.75 0 011.06 0L12 10.94l5.47-5.47a.75.75 0 111.06 1.06L13.06 12l5.47 5.47a.75.75 0 11-1.06 1.06L12 13.06l-5.47 5.47a.75.75 0 01-1.06-1.06L10.94 12 5.47 6.53a.75.75 0 010-1.06z" clipRule="evenodd" />
                        </svg>
                    </button>
                </div>
            )}

            {/* Chat panel — fills its container */}
            <div className={`flex flex-col overflow-hidden bg-[#090909] text-white ${className}`}>
                {/* Header */}
                <div className="flex h-14 shrink-0 items-center border-b border-white/10 bg-black/45 px-4 gap-2">
                    <span className="inline-flex h-2.5 w-2.5 rounded-full bg-[#f2d00d]" />
                    <span className="text-sm font-semibold tracking-wide">{resolvedTitle}</span>
                </div>

                {/* Messages */}
                <div
                    ref={messagesContainerRef}
                    className="flex-1 min-h-0 overflow-y-auto p-4 [scrollbar-width:thin] [scrollbar-color:rgba(242,208,13,0.7)_rgba(255,255,255,0.08)]"
                    style={{ overscrollBehavior: "contain", WebkitOverflowScrolling: "touch" } as React.CSSProperties}
                >
                    <div className="flex flex-col gap-3">
                        {messages.map((message) => (
                            <div
                                key={message.id}
                                className={
                                    message.role === "assistant"
                                        ? "self-start max-w-[85%] rounded-2xl rounded-tl-sm border border-white/10 bg-white/5 px-3 py-2 text-sm text-gray-100"
                                        : "self-end max-w-[85%] rounded-2xl rounded-tr-sm border border-[#f2d00d]/30 bg-[#f2d00d]/15 px-3 py-2 text-sm text-[#f2d00d]"
                                }
                            >
                                <p className="leading-relaxed whitespace-pre-wrap">{message.text}</p>

                                {message.imageCitations && message.imageCitations.length > 0 && (
                                    <div className="mt-2 flex flex-wrap gap-2">
                                        {message.imageCitations.map((citation) => (
                                            // eslint-disable-next-line @next/next/no-img-element
                                            <img
                                                key={citation.chunkId}
                                                src={`/api/image/${citation.chunkId}`}
                                                alt={citation.title ?? citation.source}
                                                className="max-h-40 w-auto cursor-zoom-in rounded-lg border border-white/10 object-contain transition-opacity hover:opacity-80"
                                                loading="lazy"
                                                onClick={() => openLightbox(`/api/image/${citation.chunkId}`)}
                                            />
                                        ))}
                                    </div>
                                )}

                                {message.pdfSources && message.pdfSources.map((pdf) => (
                                    <a
                                        key={pdf}
                                        href={`/api/pdf?file=${encodeURIComponent(pdf)}`}
                                        className="mt-2 block text-xs text-[#f2d00d]/70 underline hover:text-[#f2d00d]"
                                        target="_blank"
                                        rel="noopener noreferrer"
                                    >
                                        {lang === "ko" ? "PDF 자료 보기" : "View PDF document"}
                                        {message.pdfSources!.length > 1 ? ` (${pdf.replace(/\.pdf$/i, "")})` : ""}
                                    </a>
                                ))}
                            </div>
                        ))}

                        {isSending && (
                            <div className="self-start max-w-[85%] rounded-2xl rounded-tl-sm border border-white/10 bg-white/5 px-3 py-2 text-sm text-gray-200">
                                {copy.sendingLabel}
                            </div>
                        )}
                    </div>
                </div>

                {/* Input */}
                <div className="shrink-0 border-t border-white/10 bg-black/35 p-3" style={{ height: "72px" }}>
                    <div className="flex h-full items-center rounded-full border border-white/10 bg-black/50 px-3">
                        <input
                            type="text"
                            placeholder={copy.placeholder}
                            className="w-full bg-transparent text-sm text-white placeholder:text-gray-500 focus:outline-none"
                            value={inputValue}
                            onChange={(e) => setInputValue(e.target.value)}
                            onKeyDown={(e) => {
                                if (e.key === "Enter" && !e.shiftKey) {
                                    e.preventDefault();
                                    void sendMessage();
                                }
                            }}
                        />
                        <button
                            type="button"
                            className="ml-2 rounded-full bg-[#f2d00d]/20 p-2 text-[#f2d00d] disabled:cursor-not-allowed disabled:opacity-50"
                            disabled={isSending || inputValue.trim().length === 0}
                            onClick={() => void sendMessage()}
                        >
                            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" className="h-4 w-4">
                                <path d="M3.478 2.404a.75.75 0 00-.926.941l2.432 7.905H13.5a.75.75 0 010 1.5H4.984l-2.432 7.905a.75.75 0 00.926.94 60.519 60.519 0 0018.445-8.986.75.75 0 000-1.218A60.517 60.517 0 003.478 2.404z" />
                            </svg>
                        </button>
                    </div>
                </div>
            </div>
        </>
    );
}
