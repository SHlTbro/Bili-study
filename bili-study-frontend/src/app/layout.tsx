import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Bili-Study · 视频知识学习平台",
  description: "面向教学视频的证据锚定出题、先修图谱补漏与轻量伴学系统。",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN" className="h-full antialiased">
      <body className="min-h-full flex flex-col bg-[#fff9f0] text-slate-900">
        {children}
      </body>
    </html>
  );
}
