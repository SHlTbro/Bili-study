export default function NotFound() {
  return (
    <main className="min-h-screen flex items-center justify-center px-4 py-10 bg-[#fff9f0]">
      <section className="w-full max-w-md rounded-3xl border-2 border-slate-200 bg-white p-8 shadow-sm text-center space-y-6">
        <div className="mx-auto inline-flex items-center gap-2 rounded-2xl bg-[#ff6b35] px-4 py-2 text-white font-bold">
          <span>404</span>
          <span>Bili-Study</span>
        </div>
        <div className="space-y-2">
          <h1 className="text-2xl font-bold text-slate-900">页面不存在或已迁移</h1>
          <p className="text-sm text-slate-500">
            请通过下方正式入口进入 Bili-Study 学习空间。
          </p>
        </div>
        <div className="grid grid-cols-2 gap-3 text-sm font-semibold">
          <a
            href="/dashboard.html"
            className="rounded-2xl border-2 border-slate-200 px-4 py-3 text-slate-700 hover:border-[#ff6b35] hover:text-[#ff6b35]"
          >
            学习仪表盘
          </a>
          <a
            href="/courses.html"
            className="rounded-2xl border-2 border-slate-200 px-4 py-3 text-slate-700 hover:border-[#58cc02] hover:text-[#58cc02]"
          >
            课程中心
          </a>
          <a
            href="/chat.html"
            className="rounded-2xl border-2 border-slate-200 px-4 py-3 text-slate-700 hover:border-[#1cb0f6] hover:text-[#1cb0f6]"
          >
            AI 伴学问答
          </a>
          <a
            href="/login-register.html"
            className="rounded-2xl bg-[#ff6b35] px-4 py-3 text-white hover:opacity-90"
          >
            返回登录
          </a>
        </div>
      </section>
    </main>
  );
}
