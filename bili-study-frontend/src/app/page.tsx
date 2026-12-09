"use client";

import { useEffect } from "react";

export default function RootHomePage() {
  useEffect(() => {
    window.location.replace("/login-register.html");
  }, []);

  return (
    <main className="min-h-screen flex items-center justify-center text-sm text-slate-500 bg-[#fff9f0]">
      正在进入 Bili-Study…
    </main>
  );
}
