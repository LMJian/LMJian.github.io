/* Site navigation controls and independent desktop layout preferences. */
(() => {
  'use strict';

  for (const [selector, label] of [
    ['.toc-trigger:not(#toc-solo-trigger)', '文章目录'],
    ['#toc-popup', '文章目录'],
    ['#toc-popup-close', '关闭目录'],
    ['#back-to-top', '返回顶部'],
    ['#mode-toggle', '切换外观'],
    ['.code-header button', '复制代码'],
    ['#copy-link', '复制文章链接'],
    ['.pagination [aria-label="previous-page"]', '上一页'],
    ['.pagination [aria-label="next-page"]', '下一页']
  ]) {
    for (const element of document.querySelectorAll(selector)) {
      element.setAttribute('aria-label', label);
      element.querySelector('i')?.setAttribute('aria-hidden', 'true');
    }
  }

  document.querySelector('.pagination .active a')?.setAttribute('aria-current', 'page');
  document.querySelector('#sidebar .active a')?.setAttribute('aria-current', 'page');
  for (const disabled of document.querySelectorAll('.pagination .disabled a')) {
    disabled.inert = true;
  }
  for (const trigger of document.querySelectorAll('a.category-trigger')) {
    const name = trigger.parentElement.querySelector('a').textContent.trim();
    trigger.setAttribute('aria-label', `${name}的子分类`);
    trigger.setAttribute('aria-controls', trigger.hash.slice(1));
    // Bootstrap manages aria-expanded on the trigger, not the content.
    document.getElementById(trigger.hash.slice(1))?.removeAttribute('aria-expanded');
  }

  // Only add a tab stop when the reader needs to scroll horizontally.
  const scrollers = document.querySelectorAll('.content .table-wrapper, .content div.highlight');
  if (scrollers.length) {
    const sizes = new ResizeObserver((entries) => {
      for (const { target } of entries) {
        if (target.scrollWidth > target.clientWidth) target.tabIndex = 0;
        else target.removeAttribute('tabindex');
      }
    });
    scrollers.forEach((element) => sizes.observe(element));
  }

  const root = document.documentElement;
  const controls = [
    { id: 'nav-toggle', attribute: 'data-nav-hidden', key: 'mason.layout.nav.hidden',
      label: '左侧导航', collapseIcon: 'left', expandIcon: 'right' },
    { id: 'panel-toggle', attribute: 'data-panel-hidden', key: 'mason.layout.panel.hidden',
      label: '右侧栏', collapseIcon: 'right', expandIcon: 'left' }
  ];

  for (const control of controls) {
    const button = document.getElementById(control.id);
    if (!button || !document.getElementById(button.getAttribute('aria-controls'))) continue;

    const render = (collapsed) => {
      root.toggleAttribute(control.attribute, collapsed);
      button.setAttribute('aria-expanded', String(!collapsed));
      const action = `${collapsed ? '展开' : '收起'}${control.label}`;
      button.setAttribute('aria-label', action);
      button.title = action;
      const direction = collapsed ? control.expandIcon : control.collapseIcon;
      button.querySelector('i').className = `fa-solid fa-angles-${direction} fa-fw`;
    };

    let collapsed = false;
    try {
      collapsed = localStorage.getItem(control.key) === 'true';
    } catch {
      // Layout controls also work when the browser blocks local storage.
    }
    render(collapsed);
    button.hidden = false;

    button.addEventListener('click', () => {
      const next = !root.hasAttribute(control.attribute);
      render(next);
      try {
        localStorage.setItem(control.key, String(next));
      } catch {
        // Keep the current page usable even when preferences cannot be saved.
      }
    });
  }

  const desktop = window.matchMedia('(min-width: 850px)');
  const sidebar = document.getElementById('sidebar');
  const trigger = document.getElementById('sidebar-trigger');
  const main = document.getElementById('main-wrapper');
  const cancel = document.getElementById('search-cancel');
  const input = document.getElementById('search-input');
  const close = document.createElement('button');
  close.type = 'button';
  close.className = 'btn-close';
  close.setAttribute('aria-label', '关闭导航');
  sidebar.prepend(close);
  close.onclick = () => trigger.click();

  // Chirpy owns the drawer and mask. Mirror its state after their click handlers.
  function syncDrawer() {
    const open = document.body.hasAttribute('sidebar-display');
    sidebar.inert = !desktop.matches && !open;
    main.inert = open;
    trigger.setAttribute('aria-expanded', String(open));
    if (open) close.focus();
    else if (!desktop.matches) trigger.focus();
  }
  sidebar.inert = !desktop.matches;
  document.addEventListener('click', (event) => {
    if (event.target.closest('#sidebar-trigger, #mask')) syncDrawer();
    if (event.target.closest('#search-cancel')) {
      input.value = '';
      document.getElementById('search-trigger').focus();
    }
  });
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || event.defaultPrevented) return;
    if (main.inert) trigger.click();
    else if (cancel.offsetWidth) cancel.click();
  });
  desktop.addEventListener('change', ({ matches }) => {
    if (matches && main.inert) trigger.click();
    sidebar.inert = !matches;
  });

  const toc = window.tocbot;
  const heading = document.querySelector('.content h2');
  if (toc && heading) {
    const wideToc = window.matchMedia('(min-width: 1200px)');
    const alignToc = () => {
      const tocSelector = wideToc.matches ? '#toc' : '#toc-popup-content';
      const container = document.querySelector(tocSelector);
      if (!container) return;
      const margin = parseFloat(getComputedStyle(heading).scrollMarginTop) || 0;
      toc.refresh({
        tocSelector,
        // Chirpy uses the same popup-close callback on every TOC link.
        onClick: container.querySelector('.toc-link')?.onclick,
        // The popup scrolls to the active item even if opened immediately.
        scrollHandlerType: 'throttle',
        contentSelector: '.content',
        ignoreSelector: '[data-toc-skip]',
        headingSelector: 'h2, h3, h4',
        orderedList: false,
        scrollSmooth: false,
        collapseDepth: wideToc.matches ? 0 : 4,
        headingsOffset: margin + 1
      });
    };
    // Chirpy rebuilds the TOC on breakpoint changes; align it afterward.
    wideToc.addEventListener('change', () => requestAnimationFrame(alignToc));
    alignToc();
  }
})();
