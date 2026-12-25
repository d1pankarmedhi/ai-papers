// AI from First Principles: small, functional enhancements.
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
  var scrollers = Array.prototype.slice.call(document.querySelectorAll('figure.diagram, figure.schematic, .eq'));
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
  var chapters = Array.prototype.slice.call(document.querySelectorAll('#toc details.toc-chapter'));
  var currentChapter = null;
  var currentTarget = null;

  function openChapterForHash() {
    var id = window.location.hash ? window.location.hash.slice(1) : '';
    if (!id) return;
    var link = links.filter(function (a) { return a.getAttribute('href') === '#' + id; })[0];
    if (link) {
      var d = link.closest('details.toc-chapter');
      if (d) d.open = true;
    }
  }
  window.addEventListener('hashchange', openChapterForHash);
  openChapterForHash();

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
      if (best !== currentTarget) {
        currentTarget = best;
        var current = links.filter(function (a) { return a.getAttribute('href') === '#' + best; })[0];
        currentChapter = current ? current.closest('details.toc-chapter') : null;
        chapters.forEach(function (d) {
          var on = d === currentChapter;
          d.classList.toggle('has-active', on);
          if (on) d.open = true;
        });
        if (currentChapter) {
          var sidebar = document.querySelector('.sidebar');
          var summary = currentChapter.querySelector('summary');
          if (sidebar && summary && window.getComputedStyle(sidebar).overflowY !== 'visible') {
            var sr = sidebar.getBoundingClientRect();
            var br = summary.getBoundingClientRect();
            if (br.top < sr.top + 12 || br.bottom > sr.bottom - 12) {
              sidebar.scrollTop += br.top - sr.top - 84;
            }
          }
        }
      }
    }, { rootMargin: '-12% 0px -72% 0px', threshold: [0, 0.05, 0.2, 0.5] });
    targets.forEach(function (t) { io.observe(t); });
  }

  // Diagram walkthrough: each figure is a small motion-graphics scene.
  // SVG groups carry data-step="N" (appears at step N and stays) or
  // data-only="N" (visible only during step N). Arrows draw themselves on,
  // [data-grow] bars grow from the left, [data-flow] arrows push packets
  // along the path. prefers-reduced-motion swaps states instantly.
  (function () {
    var guideMap = window.DIAGRAM_GUIDES || {};
    var gsap = window.gsap;
    var mq = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
    var figures = Array.prototype.slice.call(document.querySelectorAll('figure.diagram'));
    var resetters = [];
    var SVG_NS = 'http://www.w3.org/2000/svg';
    var HINT = 'Pick a step to walk through how this works.';

    function prefersReduced() { return !!(mq && mq.matches); }

    figures.forEach(function (fig, idx) {
      var raw = guideMap[idx + 1] || guideMap[String(idx + 1)];
      var steps = Array.isArray(raw) ? raw : (raw && raw.steps) || [];
      var svg = fig.querySelector('svg');
      if (!steps.length || !svg || !svg.viewBox) return;
      steps = steps.map(function (s) {
        return { title: s.title || '', say: s.say || '' };
      });

      // ---- collect scene units (outermost data-step / data-only groups) ----
      var units = [];
      Array.prototype.forEach.call(svg.querySelectorAll('[data-step], [data-only]'), function (el) {
        if (el.parentElement && el.parentElement.closest('[data-step], [data-only]')) return;
        var stepAttr = parseInt(el.getAttribute('data-step'), 10);
        var onlyAttr = parseInt(el.getAttribute('data-only'), 10);
        var u = {
          el: el,
          step: isNaN(stepAttr) ? -1 : Math.max(0, stepAttr - 1),
          only: isNaN(onlyAttr) ? -1 : Math.max(0, onlyAttr - 1),
          arrows: [], grows: [], flows: []
        };
        Array.prototype.forEach.call(el.querySelectorAll('path'), function (p) {
          if (!p.matches('.arr, .arrw, .arrg, .arra, .arr2')) return;
          var len = 0;
          try { len = p.getTotalLength() || 0; } catch (e) {}
          if (len <= 0) return;
          var rec = { el: p, len: len };
          u.arrows.push(rec);
          if (p.hasAttribute('data-flow')) u.flows.push(rec);
        });
        Array.prototype.forEach.call(el.querySelectorAll('[data-grow]'), function (g) { u.grows.push(g); });
        units.push(u);
      });

      function unitActive(u, k) {
        if (k < 0) return true;
        if (u.only >= 0) return u.only === k;
        return u.step <= k;
      }
      function unitEntering(u, k, prev) {
        if (k < 0 || prev === k) return false;
        if (u.only >= 0) return u.only === k;
        return u.step === k;
      }
      function unitTarget(u, k) {
        if (k < 0) return 1;
        if (u.only >= 0) return u.only === k ? 1 : 0;
        if (u.step === k) return 1;
        return u.step < k ? 0.82 : 0.62;
      }

      // ---- flow packets along [data-flow] arrows ----
      var flowTweens = [];
      var flowPaused = false;
      var flowToken = 0;

      function stopFlows() {
        flowToken += 1;
        flowTweens.forEach(function (t) { t.kill(); });
        flowTweens = [];
        flowPaused = false;
        Array.prototype.forEach.call(svg.querySelectorAll('.flow-dot'), function (n) { n.remove(); });
      }

      function startFlows(k) {
        stopFlows();
        if (prefersReduced() || !gsap || k < 0) return;
        var token = flowToken;
        units.forEach(function (u) {
          if (!u.flows.length) return;
          var activeNow = u.only >= 0 ? u.only === k : u.step === k;
          if (!activeNow) return;
          u.flows.forEach(function (rec, ai) {
            for (var n = 0; n < 2; n++) {
              var dot = document.createElementNS(SVG_NS, 'circle');
              dot.setAttribute('r', '3.4');
              dot.setAttribute('class', 'flow-dot');
              dot.style.opacity = '0';
              svg.appendChild(dot);
              var proxy = { t: 0 };
              var dur = rec.len > 300 ? 2.1 : 1.45;
              var tween = gsap.to(proxy, {
                t: 1,
                duration: dur,
                ease: 'none',
                repeat: -1,
                delay: n * dur * 0.5 + ai * 0.22,
                onUpdate: (function (dot, rec, proxy) {
                  return function () {
                    if (token !== flowToken) return;
                    var pt = rec.el.getPointAtLength(proxy.t * rec.len);
                    dot.setAttribute('cx', pt.x);
                    dot.setAttribute('cy', pt.y);
                    dot.style.opacity = String(Math.sin(Math.PI * proxy.t) * 0.95);
                  };
                })(dot, rec, proxy)
              });
              flowTweens.push(tween);
            }
          });
        });
      }
      function pauseFlows() {
        if (flowPaused) return;
        flowPaused = true;
        flowTweens.forEach(function (t) { t.pause(); });
      }
      function resumeFlows() {
        if (!flowPaused) return;
        flowPaused = false;
        flowTweens.forEach(function (t) { t.resume(); });
      }

      // ---- player UI ----
      var wrap = document.createElement('div');
      wrap.className = 'fig-player';
      var bar = document.createElement('div');
      bar.className = 'fig-bar';

      var backBtn = document.createElement('button');
      backBtn.type = 'button'; backBtn.className = 'fig-back'; backBtn.textContent = 'Back';
      var nextBtn = document.createElement('button');
      nextBtn.type = 'button'; nextBtn.className = 'fig-next'; nextBtn.textContent = 'Next';

      var ticks = document.createElement('div');
      ticks.className = 'fig-ticks';
      ticks.setAttribute('role', 'group');
      ticks.setAttribute('aria-label', 'Diagram steps');
      var tickBtns = steps.map(function (s, i) {
        var b = document.createElement('button');
        b.type = 'button';
        b.className = 'fig-tick';
        b.textContent = String(i + 1);
        b.setAttribute('aria-label', 'Step ' + (i + 1) + (s.title ? ': ' + s.title : ''));
        b.addEventListener('click', function () { jumpTo(i); });
        ticks.appendChild(b);
        return b;
      });

      var count = document.createElement('span');
      count.className = 'fig-count';

      bar.appendChild(backBtn); bar.appendChild(nextBtn);
      bar.appendChild(ticks); bar.appendChild(count);

      var note = document.createElement('p');
      note.className = 'fig-note';
      note.setAttribute('aria-live', 'polite');
      note.setAttribute('aria-atomic', 'true');
      var noteTitle = document.createElement('b');
      noteTitle.className = 'fig-note-title';
      var noteBody = document.createElement('span');
      note.appendChild(noteTitle); note.appendChild(noteBody);

      wrap.appendChild(bar); wrap.appendChild(note);
      var cap = fig.querySelector('figcaption');
      if (cap && cap.parentNode === fig) fig.insertBefore(wrap, cap); else fig.appendChild(wrap);

      var idxNow = -1;

      function markOff(btn, off) {
        if (off) btn.setAttribute('aria-disabled', 'true');
        else btn.removeAttribute('aria-disabled');
      }
      function renderNote(k) {
        noteTitle.textContent = k >= 0 && steps[k].title ? steps[k].title : '';
        noteBody.textContent = k >= 0 ? steps[k].say : HINT;
        count.textContent = k < 0 ? steps.length + ' steps' : 'Step ' + (k + 1) + ' of ' + steps.length;
        tickBtns.forEach(function (b, i) {
          b.classList.toggle('done', k >= 0 && i < k);
          b.classList.toggle('now', i === k);
          if (i === k) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
        });
        markOff(backBtn, k <= 0);
        markOff(nextBtn, k >= steps.length - 1);
      }

      function clearArrow(rec) {
        if (gsap) gsap.killTweensOf(rec.el);
        rec.el.style.strokeDasharray = '';
        rec.el.style.strokeDashoffset = '';
        rec.el.style.opacity = '';
      }
      function hideArrow(rec) {
        if (gsap) gsap.killTweensOf(rec.el);
        rec.el.style.strokeDasharray = rec.len;
        rec.el.style.strokeDashoffset = rec.len;
        rec.el.style.opacity = '0';
      }

      function applyUnit(u, k, prev, animate) {
        var op = unitTarget(u, k);
        var active = unitActive(u, k);
        var entering = animate && !prefersReduced() && unitEntering(u, k, prev);
        var anim = animate && !prefersReduced() && gsap;

        if (anim) {
          if (entering) {
            gsap.fromTo(u.el, { opacity: Math.min(op, 0.2) }, { opacity: op, duration: 0.4, ease: 'power2.out', overwrite: 'auto' });
            if (u.only < 0) gsap.fromTo(u.el, { y: 7 }, { y: 0, duration: 0.55, ease: 'power3.out', overwrite: 'auto' });
          } else {
            gsap.to(u.el, { opacity: op, duration: 0.4, ease: 'power2.out', overwrite: 'auto' });
          }
        } else {
          if (gsap) gsap.killTweensOf(u.el);
          u.el.style.opacity = op === 1 ? '' : String(op);
          if (gsap) gsap.set(u.el, { y: 0 });
        }

        u.arrows.forEach(function (rec) {
          if (active) {
            if (entering && anim) {
              gsap.killTweensOf(rec.el);
              rec.el.style.opacity = '';
              gsap.set(rec.el, { strokeDasharray: rec.len, strokeDashoffset: rec.len });
              gsap.to(rec.el, { strokeDashoffset: 0, duration: 0.8, ease: 'power2.inOut', overwrite: 'auto' });
            } else {
              clearArrow(rec);
            }
          } else {
            hideArrow(rec);
          }
        });

        u.grows.forEach(function (g) {
          var show = k < 0 || active;
          if (anim) {
            if (show && entering) {
              gsap.fromTo(g, { scaleX: 0, transformOrigin: 'left center' }, { scaleX: 1, duration: 0.85, ease: 'power3.out', overwrite: 'auto' });
            } else {
              gsap.to(g, { scaleX: show ? 1 : 0, transformOrigin: 'left center', duration: 0.45, ease: 'power2.out', overwrite: 'auto' });
            }
          } else {
            if (gsap) gsap.killTweensOf(g);
            g.style.transform = show ? '' : 'scaleX(0)';
            if (g.style.transformBox === undefined) g.style.transformOrigin = 'left center';
          }
        });
      }

      function go(k, animate) {
        var prev = idxNow;
        idxNow = k;
        units.forEach(function (u) { applyUnit(u, k, prev, animate); });
        stopFlows();
        startFlows(k);
        renderNote(k);
      }

      resetters.push(function () {
        flowPaused = false;
        go(-1, false);
      });

      backBtn.addEventListener('click', function () {
        if (idxNow <= 0) return;
        go(idxNow - 1, true);
      });

      nextBtn.addEventListener('click', function () {
        if (idxNow >= steps.length - 1) return;
        go(idxNow < 0 ? 0 : idxNow + 1, true);
      });

      function jumpTo(i) {
        go(i, true);
      }

      document.addEventListener('visibilitychange', function () {
        if (document.hidden) pauseFlows();
        else resumeFlows();
      });
      window.addEventListener('pagehide', function () { pauseFlows(); });
      if ('IntersectionObserver' in window) {
        var pio = new IntersectionObserver(function (entries) {
          entries.forEach(function (en) {
            if (en.isIntersecting) resumeFlows();
            else pauseFlows();
          });
        }, { threshold: 0 });
        pio.observe(fig);
      }

      go(-1, false);
    });

    window.addEventListener('beforeprint', function () {
      resetters.forEach(function (reset) { reset(); });
    });
  })();

  // Share and cite: copy actions with visible status; email link follows the current address.
  (function () {
    var status = document.querySelector('.share-status');
    function announce(msg) {
      if (!status) return;
      status.textContent = msg;
      clearTimeout(announce._t);
      announce._t = setTimeout(function () { status.textContent = ''; }, 3500);
    }
    function copy(text, okMsg) {
      function fallback() {
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.top = '-1000px';
        document.body.appendChild(ta);
        ta.select();
        var ok = false;
        try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
        document.body.removeChild(ta);
        announce(ok ? okMsg : 'Copy failed. Select the text and copy it by hand.');
      }
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { announce(okMsg); }, fallback);
      } else {
        fallback();
      }
    }
    function bind(id, getText, okMsg) {
      var btn = document.getElementById(id);
      if (!btn) return;
      btn.addEventListener('click', function () { copy(getText(), okMsg); });
    }
    bind('copy-link', function () { return window.location.href; }, 'Page link copied to the clipboard.');
    bind('copy-cite', function () {
      var el = document.getElementById('cite-plain');
      return el ? el.textContent.replace(/\s+/g, ' ').trim() : '';
    }, 'Citation copied to the clipboard.');
    bind('copy-bibtex', function () {
      var el = document.getElementById('cite-bibtex');
      return el ? el.textContent.trim() : '';
    }, 'BibTeX entry copied to the clipboard.');
    var email = document.getElementById('share-email');
    if (email) {
      var subject = 'AI from First Principles';
      email.href = 'mailto:?subject=' + encodeURIComponent(subject) +
        '&body=' + encodeURIComponent(subject + '\n' + window.location.href);
    }
  })();
})();
