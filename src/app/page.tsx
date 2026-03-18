import ChatBot from "@/components/ChatBot";

export default function Home() {
  return (
    <main className="h-screen w-screen">
      <ChatBot defaultLang="ko" className="h-full w-full" />
    </main>
  );
}
