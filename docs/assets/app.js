// LLM Inference from First Principles — small progressive enhancements
(function () {
  var root = document.documentElement;

  // theme
  var saved = null;
  try { saved = localStorage.getItem('inf-theme'); } catch (e) {}
  if (saved) root.setAttribute('data-theme', saved);
  else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    root.setAttribute('data-theme', 'dark');
  }
  var themeBtn = document.getElementById('theme-toggle');
  if (themeBtn) {
    var sync = function () {
      themeBtn.textContent = root.getAttribute('data-theme') === 'dark' ? '☀ Light' : '☾ Dark';
    };
    sync();
    themeBtn.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('inf-theme', next); } catch (e) {}
      sync();
    });
  }

  // mobile nav
  var navBtn = document.getElementById('nav-toggle');
  var nav = document.getElementById('toc');
  if (navBtn && nav) {
    navBtn.addEventListener('click', function () {
      nav.classList.toggle('open');
      navBtn.setAttribute('aria-expanded', nav.classList.contains('open') ? 'true' : 'false');
    });
    nav.addEventListener('click', function (e) {
      if (e.target.tagName === 'A' && window.innerWidth <= 1080) {
        nav.classList.remove('open');
        navBtn.setAttribute('aria-expanded', 'false');
      }
    });
  }

  // progress bar + back to top
  var bar = document.getElementById('progress');
  var top = document.getElementById('totop');
  var onScroll = function () {
    var h = document.documentElement;
    var max = h.scrollHeight - h.clientHeight;
    var pct = max > 0 ? (h.scrollTop / max) * 100 : 0;
    if (bar) bar.style.width = pct + '%';
    if (top) top.classList.toggle('show', h.scrollTop > 600);
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
  if (top) top.addEventListener('click', function () {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  // active TOC link
  var links = Array.prototype.slice.call(document.querySelectorAll('#toc a[href^="#"]'));
  var targets = links.map(function (a) {
    return document.getElementById(a.getAttribute('href').slice(1));
  });
  if ('IntersectionObserver' in window && targets.length) {
    var visible = {};
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        visible[en.target.id] = en.isIntersecting ? en.intersectionRatio : 0;
      });
      var best = null, bestRatio = 0;
      targets.forEach(function (t) {
        if (!t) return;
        var r = visible[t.id] || 0;
        if (r > bestRatio) { bestRatio = r; best = t.id; }
      });
      if (!best) return;
      links.forEach(function (a) {
        a.classList.toggle('active', a.getAttribute('href') === '#' + best);
      });
    }, { rootMargin: '-10% 0px -70% 0px', threshold: [0, 0.05, 0.2, 0.5] });
    targets.forEach(function (t) { if (t) io.observe(t); });
  }
})();
