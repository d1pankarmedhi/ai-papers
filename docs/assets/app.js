// How LLMs Actually Get Fast: small, functional enhancements.
(function () {
  var root = document.documentElement;
  var THEME_KEY = 'inf-theme';

  // Theme: system preference by default, explicit choice saved.
  var saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch (e) {}
  if (saved === 'dark' || saved === 'light') {
    root.setAttribute('data-theme', saved);
  } else if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
    root.setAttribute('data-theme', 'dark');
  }

  var themeBtn = document.getElementById('theme-toggle');
  function syncThemeLabel() {
    if (!themeBtn) return;
    var dark = root.getAttribute('data-theme') === 'dark';
    themeBtn.textContent = dark ? 'Light theme' : 'Dark theme';
    themeBtn.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  }
  syncThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
      syncThemeLabel();
    });
  }

  // Mobile contents: labelled button, Escape closes and returns focus to it.
  var navBtn = document.getElementById('nav-toggle');
  var nav = document.getElementById('toc');
  function closeNav(returnFocus) {
    if (!nav || !navBtn) return;
    nav.classList.remove('open');
    navBtn.setAttribute('aria-expanded', 'false');
    if (returnFocus) navBtn.focus();
  }
  if (navBtn && nav) {
    navBtn.addEventListener('click', function () {
      var open = nav.classList.toggle('open');
      navBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && nav.classList.contains('open')) closeNav(true);
    });
    nav.addEventListener('click', function (e) {
      if (e.target.closest && e.target.closest('a') && window.innerWidth <= 1100) closeNav(false);
    });
  }

  // Reading progress bar and back-to-top button.
  var bar = document.getElementById('progress');
  var toTop = document.getElementById('totop');
  function onScroll() {
    var h = document.documentElement;
    var max = h.scrollHeight - h.clientHeight;
    var pct = max > 0 ? (h.scrollTop / max) * 100 : 0;
    if (bar) bar.style.width = pct + '%';
    if (toTop) toTop.classList.toggle('show', h.scrollTop > 600);
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  window.addEventListener('resize', onScroll);
  onScroll();
  if (toTop) {
    toTop.addEventListener('click', function () {
      var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' });
    });
  }

  // Blocks that scroll sideways on small screens must be reachable by keyboard (WCAG 2.1.1).
  var scrollers = Array.prototype.slice.call(document.querySelectorAll('figure.diagram, .eq'));
  function syncFigureScroll() {
    scrollers.forEach(function (box) {
      var scrolls = box.scrollWidth > box.clientWidth + 2;
      if (scrolls) {
        if (!box.hasAttribute('tabindex')) {
          box.setAttribute('tabindex', '0');
          box.setAttribute('role', 'group');
          var cap = box.querySelector('figcaption');
          var name = cap ? cap.textContent.replace(/\s+/g, ' ').trim().slice(0, 180) : 'Formula block';
          box.setAttribute('aria-label', name);
        }
      } else if (box.getAttribute('tabindex') === '0') {
        box.removeAttribute('tabindex');
        box.removeAttribute('role');
        box.removeAttribute('aria-label');
      }
    });
  }
  window.addEventListener('resize', syncFigureScroll);
  syncFigureScroll();

  // Active contents link, driven by which section is on screen.
  var links = Array.prototype.slice.call(document.querySelectorAll('#toc a[href^="#"]'));
  var targets = links.map(function (a) {
    return document.getElementById(a.getAttribute('href').slice(1));
  }).filter(Boolean);
  if ('IntersectionObserver' in window && targets.length) {
    var ratios = {};
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        ratios[en.target.id] = en.isIntersecting ? en.intersectionRatio : 0;
      });
      var best = null, bestRatio = 0;
      targets.forEach(function (t) {
        var r = ratios[t.id] || 0;
        if (r > bestRatio) { bestRatio = r; best = t.id; }
      });
      if (!best) return;
      links.forEach(function (a) {
        var on = a.getAttribute('href') === '#' + best;
        a.classList.toggle('active', on);
        if (on) a.setAttribute('aria-current', 'true');
        else a.removeAttribute('aria-current');
      });
    }, { rootMargin: '-12% 0px -72% 0px', threshold: [0, 0.05, 0.2, 0.5] });
    targets.forEach(function (t) { io.observe(t); });
  }

  // Diagram process animation (GSAP): one-shot per figure, functional only,
  // skipped entirely when the visitor prefers reduced motion.
  var gsap = window.gsap;
  var motionQuery = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
  if (gsap && 'IntersectionObserver' in window) {
    var motionOK = motionQuery ? !motionQuery.matches : true;
    if (motionOK) {
      var figList = Array.prototype.slice.call(document.querySelectorAll('figure.diagram'));
      var ARROW_SEL = '.arr, .arrw, .arrg, .arr2';
      var SKIP_SEL = '.grid, .axis, .dim';
      var EASE = 'power2.out';

      var animateFigure = function (fig) {
        if (motionQuery && motionQuery.matches) return;
        var svg = fig.querySelector('svg');
        if (!svg) return;
        var els = Array.prototype.slice.call(svg.querySelectorAll('rect, text, path, line, polyline, circle, ellipse')).filter(function (el) {
          if (el.closest('defs')) return false;
          if (el.matches && el.matches(SKIP_SEL)) return false;
          return true;
        });
        if (!els.length) return;
        var stagger = Math.max(0.014, Math.min(0.045, 1.9 / els.length));
        var tl = gsap.timeline({ defaults: { ease: EASE } });
        els.forEach(function (el, i) {
          var at = i * stagger;
          var drawable = el.matches && el.matches(ARROW_SEL) && typeof el.getTotalLength === 'function';
          if (drawable) {
            var len = el.getTotalLength();
            if (len > 0) {
              gsap.set(el, { strokeDasharray: len, strokeDashoffset: len });
              tl.fromTo(el, { opacity: 0 }, { opacity: 1, duration: 0.2 }, at);
              tl.to(el, { strokeDashoffset: 0, duration: 0.5, ease: 'power1.inOut' }, at);
              return;
            }
          }
          if (el.hasAttribute('transform')) {
            tl.fromTo(el, { opacity: 0 }, { opacity: 1, duration: 0.4 }, at);
          } else {
            tl.fromTo(el, { opacity: 0, y: 5 }, { opacity: 1, y: 0, duration: 0.4 }, at);
          }
        });
      };

      figList.forEach(function (fig) {
        var seen = false;
        var io = new IntersectionObserver(function (entries) {
          entries.forEach(function (en) {
            if (!en.isIntersecting || seen) return;
            seen = true;
            io.unobserve(fig);
            animateFigure(fig);
          });
        }, { threshold: 0.12, rootMargin: '0px 0px -4% 0px' });
        io.observe(fig);
      });

      window.addEventListener('beforeprint', function () {
        figList.forEach(function (fig) {
          gsap.set(fig.querySelectorAll('*'), { clearProps: 'all' });
        });
      });
    }
  }
})();
