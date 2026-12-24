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

  // Diagram walkthrough player: Play / Pause / Next with a caption per step.
  // Elements not yet discussed are dimmed; GSAP animates each reveal and
  // draws arrows; prefers-reduced-motion swaps states instantly.
  (function () {
    var guideMap = window.DIAGRAM_GUIDES || {};
    var gsap = window.gsap;
    var mq = window.matchMedia ? window.matchMedia('(prefers-reduced-motion: reduce)') : null;
    var figures = Array.prototype.slice.call(document.querySelectorAll('figure.diagram'));
    var players = [];

    function prefersReduced() { return !!(mq && mq.matches); }
    function stepDuration() { return prefersReduced() ? 0 : 0.4; }

    function samplePoint(svg, el, usePathMid) {
      try {
        if (usePathMid && typeof el.getPointAtLength === 'function') {
          var p = el.getPointAtLength(el.getTotalLength() / 2);
          return { x: p.x, y: p.y };
        }
        var sb = svg.getBoundingClientRect();
        var vb = svg.viewBox.baseVal;
        if (!sb.width || !sb.height) return { x: -1, y: -1 };
        var b = el.getBoundingClientRect();
        return {
          x: ((b.left + b.width / 2) - sb.left) * (vb.width / sb.width) + vb.x,
          y: ((b.top + b.height / 2) - sb.top) * (vb.height / sb.height) + vb.y
        };
      } catch (e) { return { x: -1, y: -1 }; }
    }

    figures.forEach(function (fig, idx) {
      var steps = guideMap[idx + 1] || guideMap[String(idx + 1)];
      var svg = fig.querySelector('svg');
      if (!steps || !steps.length || !svg || !svg.viewBox) return;

      var W = svg.viewBox.baseVal.width || 760;
      var H = svg.viewBox.baseVal.height || 300;
      var items = [];
      Array.prototype.forEach.call(svg.querySelectorAll('rect, text, path, line, polyline, circle, ellipse'), function (el) {
        if (el.closest('defs')) return;
        if (el.matches('.grid, .axis')) return;
        var tag = el.tagName.toLowerCase();
        var always = false;
        if (tag === 'rect') {
          var area = 0;
          try { area = el.width.baseVal.value * el.height.baseVal.value; } catch (e) {}
          if (area > 0.22 * W * H) always = true;
        }
        var base = parseFloat(window.getComputedStyle(el).opacity);
        if (isNaN(base)) base = 1;
        var isArrow = el.matches('.arr, .arrw, .arrg, .arr2') && typeof el.getTotalLength === 'function';
        var len = 0;
        if (isArrow) { try { len = el.getTotalLength() || 0; } catch (e) { len = 0; } }
        items.push({
          el: el, base: base, always: always, arrow: isArrow && len > 0, len: len,
          pt: samplePoint(svg, el, isArrow && len > 0),
          step: always ? -1 : Infinity, shown: true, drawn: true
        });
      });

      steps.forEach(function (step, si) {
        var boxes = (step.boxes || []).slice();
        if (step.box) boxes.push(step.box);
        items.forEach(function (it) {
          if (it.always || it.step !== Infinity) return;
          for (var b = 0; b < boxes.length; b++) {
            var bx = boxes[b];
            if (it.pt.x >= bx[0] && it.pt.x <= bx[2] && it.pt.y >= bx[1] && it.pt.y <= bx[3]) { it.step = si; break; }
          }
        });
      });
      var lastStep = steps.length - 1;
      items.forEach(function (it) { if (!it.always && it.step === Infinity) it.step = lastStep; });

      // Player UI
      var wrap = document.createElement('div');
      wrap.className = 'fig-player';
      wrap.setAttribute('role', 'group');
      wrap.setAttribute('aria-label', 'Diagram walkthrough');
      var playBtn = document.createElement('button'); playBtn.type = 'button'; playBtn.className = 'fig-play'; playBtn.textContent = 'Play';
      var backBtn = document.createElement('button'); backBtn.type = 'button'; backBtn.className = 'fig-back'; backBtn.textContent = 'Back';
      var nextBtn = document.createElement('button'); nextBtn.type = 'button'; nextBtn.className = 'fig-next'; nextBtn.textContent = 'Next';
      var count = document.createElement('span'); count.className = 'fig-count';
      var note = document.createElement('p');
      note.className = 'fig-note';
      note.setAttribute('aria-live', 'polite');
      note.setAttribute('aria-atomic', 'true');
      wrap.appendChild(playBtn); wrap.appendChild(backBtn); wrap.appendChild(nextBtn); wrap.appendChild(count); wrap.appendChild(note);
      var cap = fig.querySelector('figcaption');
      if (cap && cap.parentNode === fig) fig.insertBefore(wrap, cap); else fig.appendChild(wrap);

      var DIM = 0.22;
      var HINT = 'Press Play to walk through how this works.';
      var idxNow = -1, timerId = null, playing = false;

      function clearTimer() { if (timerId) { clearTimeout(timerId); timerId = null; } }
      function markOff(btn, off) {
        if (off) btn.setAttribute('aria-disabled', 'true');
        else btn.removeAttribute('aria-disabled');
      }
      function syncButtons() {
        markOff(backBtn, idxNow <= 0);
        if (idxNow < 0) nextBtn.removeAttribute('aria-disabled');
        else markOff(nextBtn, idxNow >= steps.length - 1);
      }

      function tweenOpacity(el, value, d, from) {
        if (gsap && d > 0) {
          if (from != null) gsap.fromTo(el, { opacity: from }, { opacity: value, duration: d, ease: 'power2.out', overwrite: 'auto' });
          else gsap.to(el, { opacity: value, duration: d, ease: 'power2.out', overwrite: 'auto' });
        } else {
          if (gsap) gsap.killTweensOf(el);
          el.style.opacity = value;
        }
      }

      function clearArrow(it) {
        if (gsap) gsap.killTweensOf(it.el);
        it.el.style.strokeDasharray = '';
        it.el.style.strokeDashoffset = '';
      }

      function paint(i, animate) {
        var d = animate ? stepDuration() : 0;
        items.forEach(function (it) {
          var on = it.always || it.step <= i;
          if (it.arrow) {
            if (on) {
              if (!it.drawn) {
                it.drawn = true;
                if (gsap && d > 0) {
                  gsap.killTweensOf(it.el);
                  gsap.set(it.el, { strokeDasharray: it.len, strokeDashoffset: it.len });
                  gsap.fromTo(it.el, { opacity: Math.min(it.base, it.base * DIM) }, { opacity: it.base, duration: d, ease: 'power2.out', overwrite: 'auto' });
                  gsap.to(it.el, { strokeDashoffset: 0, duration: Math.max(0.45, d * 1.25), ease: 'power1.inOut', overwrite: 'auto' });
                } else {
                  clearArrow(it);
                  it.el.style.opacity = it.base;
                }
              } else {
                tweenOpacity(it.el, it.base, d);
              }
            } else {
              it.drawn = false;
              if (gsap && d > 0) {
                gsap.killTweensOf(it.el);
                gsap.set(it.el, { strokeDasharray: it.len, strokeDashoffset: it.len });
                gsap.to(it.el, { opacity: it.base * DIM, duration: d, ease: 'power2.out', overwrite: 'auto' });
              } else {
                if (gsap) gsap.killTweensOf(it.el);
                it.el.style.strokeDasharray = it.len;
                it.el.style.strokeDashoffset = it.len;
                it.el.style.opacity = it.base * DIM;
              }
            }
            it.shown = on;
            return;
          }
          if (on) {
            var fromHidden = !it.shown && !it.always;
            it.shown = true;
            if (gsap && d > 0 && fromHidden) tweenOpacity(it.el, it.base, d, it.base * DIM);
            else tweenOpacity(it.el, it.base, d);
          } else {
            it.shown = false;
            tweenOpacity(it.el, it.base * DIM, d);
          }
        });
        note.textContent = steps[i].say;
        count.textContent = 'Step ' + (i + 1) + ' of ' + steps.length;
        syncButtons();
      }

      function begin() {
        var d = stepDuration();
        items.forEach(function (it) {
          if (gsap) gsap.killTweensOf(it.el);
          it.shown = !!(it.always || it.step === 0);
          if (it.arrow) {
            it.drawn = it.shown;
            if (it.shown) {
              clearArrow(it);
              it.el.style.opacity = it.base;
            } else if (gsap && d > 0) {
              gsap.set(it.el, { strokeDasharray: it.len, strokeDashoffset: it.len, opacity: it.base * DIM });
            } else {
              it.el.style.strokeDasharray = it.len;
              it.el.style.strokeDashoffset = it.len;
              it.el.style.opacity = it.base * DIM;
            }
          } else {
            var target = it.always || it.step === 0 ? it.base : it.base * DIM;
            if (gsap && d > 0) gsap.to(it.el, { opacity: target, duration: d, ease: 'power2.out', overwrite: 'auto' });
            else it.el.style.opacity = target;
          }
        });
        idxNow = 0;
        note.textContent = steps[0].say;
        count.textContent = 'Step 1 of ' + steps.length;
        syncButtons();
      }

      function finish() {
        clearTimer();
        playing = false;
        playBtn.textContent = 'Replay';
        syncButtons();
      }

      function pauseAuto() {
        if (!playing) return;
        playing = false;
        clearTimer();
        playBtn.textContent = idxNow >= steps.length - 1 ? 'Replay' : 'Play';
      }

      function schedule() {
        clearTimer();
        if (!playing) return;
        var txt = steps[idxNow].say || '';
        var words = txt.trim().split(/\s+/).length;
        var ms = Math.min(12000, Math.max(3200, words * 300 + 1500));
        timerId = setTimeout(function () {
          timerId = null;
          if (!playing) return;
          if (idxNow >= steps.length - 1) { finish(); return; }
          idxNow += 1;
          paint(idxNow, true);
          if (idxNow >= steps.length - 1) finish(); else schedule();
        }, ms);
      }

      var api = {
        pause: function () { pauseAuto(); },
        reset: function () {
          clearTimer(); playing = false; idxNow = -1;
          items.forEach(function (it) {
            if (gsap) gsap.killTweensOf(it.el);
            it.el.style.opacity = '';
            if (it.arrow) { it.el.style.strokeDasharray = ''; it.el.style.strokeDashoffset = ''; }
          });
          playBtn.textContent = 'Play';
          syncButtons();
          count.textContent = steps.length + ' steps';
          note.textContent = HINT;
        }
      };
      players.push(api);

      playBtn.addEventListener('click', function () {
        if (playing) { pauseAuto(); return; }
        players.forEach(function (p) { if (p !== api) p.pause(); });
        if (idxNow < 0 || idxNow >= steps.length - 1) begin();
        playing = true;
        playBtn.textContent = 'Pause';
        syncButtons();
        schedule();
      });

      backBtn.addEventListener('click', function () {
        if (idxNow <= 0) return;
        pauseAuto();
        idxNow -= 1;
        paint(idxNow, true);
        playBtn.textContent = 'Play';
      });

      nextBtn.addEventListener('click', function () {
        if (nextBtn.getAttribute('aria-disabled') === 'true') return;
        if (idxNow < 0) {
          players.forEach(function (p) { if (p !== api) p.pause(); });
          begin();
          playing = false;
          playBtn.textContent = 'Play';
          return;
        }
        pauseAuto();
        idxNow += 1;
        paint(idxNow, true);
        if (idxNow >= steps.length - 1) finish();
        else playBtn.textContent = 'Play';
      });

      document.addEventListener('visibilitychange', function () { if (document.hidden) api.pause(); });
      window.addEventListener('pagehide', function () { api.pause(); });
      if ('IntersectionObserver' in window) {
        var pio = new IntersectionObserver(function (entries) {
          entries.forEach(function (en) { if (!en.isIntersecting) api.pause(); });
        }, { threshold: 0 });
        pio.observe(fig);
      }

      markOff(backBtn, true);
      markOff(nextBtn, false);
      count.textContent = steps.length + ' steps';
      note.textContent = HINT;
    });

    window.addEventListener('beforeprint', function () {
      players.forEach(function (p) { p.reset(); });
    });
  })();
})();
