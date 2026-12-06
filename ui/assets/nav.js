/* Shared top navigation. Each page sets <body data-page="...">. */
(function () {
  const PAGES = [
    ['Overview', 'index.html', 'overview'],
    ['Valuate', 'valuate.html', 'valuate'],
    ['Performance', 'performance.html', 'performance'],
    ['Audit', 'audit.html', 'audit'],
  ];
  const active = document.body.dataset.page || 'overview';

  const link = ([label, href, key]) => {
    const on = key === active;
    const cls = on
      ? 'h-full inline-flex items-center border-b-2 border-light-primary dark:border-dark-primary text-light-on-surface dark:text-dark-on-surface font-label text-label-lg'
      : 'h-full inline-flex items-center border-b-2 border-transparent text-light-on-surface-variant dark:text-dark-on-surface-variant hover:text-light-on-surface dark:hover:text-dark-on-surface font-label text-label-lg transition-colors duration-state-change';
    return `<a href="${href}" class="${cls}"${on ? ' aria-current="page"' : ''}>${label}</a>`;
  };

  const host = document.getElementById('topnav');
  if (!host) return;
  host.outerHTML = `
  <header class="h-14 shrink-0 bg-light-surface-container-lowest dark:bg-dark-surface-container-lowest border-b border-light-outline-variant dark:border-dark-outline-variant px-6 flex items-center justify-between gap-6">
    <a href="index.html" class="flex items-center gap-2.5">
      <div class="w-7 h-7 rounded-md bg-light-primary/15 dark:bg-dark-primary/15 border border-light-primary/30 dark:border-dark-primary/30 flex items-center justify-center text-light-primary dark:text-dark-primary">
        <span class="material-symbols-outlined text-headline-md">candlestick_chart</span>
      </div>
      <span class="font-headline text-title-md text-light-on-surface dark:text-dark-on-surface">Veritas FI</span>
    </a>
    <nav class="flex items-center gap-6 h-full" aria-label="Primary Navigation">
      ${PAGES.map(link).join('\n      ')}
    </nav>
    <div class="flex items-center gap-3">
      <span id="nav-source" class="hidden sm:inline-flex items-center px-2.5 py-0.5 rounded-sm bg-light-primary-container/40 dark:bg-dark-primary/15 text-light-primary dark:text-dark-primary border border-light-primary/30 dark:border-dark-primary/30 font-label text-label-sm">engine</span>
      <div class="w-8 h-8 rounded-full bg-light-primary/20 dark:bg-dark-primary/20 text-light-primary dark:text-dark-primary flex items-center justify-center font-mono text-mono-sm font-semibold">TR</div>
    </div>
  </header>`;
})();
