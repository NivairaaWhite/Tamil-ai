/* Tamil AI web UI: streaming chat against the OpenAI-compatible API served from the same origin.
 * All dynamic content is built with DOM APIs and textContent, never from HTML strings, so model
 * output cannot inject markup. */
(function () {
  'use strict';

  var $ = function (s) { return document.querySelector(s); };

  /* ---------------------------------------------------------------- storage */
  var store = {
    get: function (k, d) {
      try { var v = localStorage.getItem('tamilai.' + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; }
    },
    set: function (k, v) { try { localStorage.setItem('tamilai.' + k, JSON.stringify(v)); } catch (e) { /* private mode */ } }
  };

  /* ------------------------------------------------------------------- i18n */
  var STR = {
    en: {
      new_chat: 'New chat', settings: 'Settings', close: 'Done', send: 'Send', stop: 'Stop',
      attach: 'Attach image', remove_image: 'Remove image', placeholder: 'Ask in Tamil or English',
      message: 'Message', empty_hint: 'Ask in Tamil or English.', copy: 'Copy', copied: 'Copied',
      retry: 'Try again', you: 'You said:', assistant: 'Tamil AI said:', cut_off: 'The reply stopped at the length limit.',
      stopped: 'Stopped.', tool_used: 'Used {name}', conversation: 'Conversation',
      e_network: 'Cannot reach the server. Check that it is running, then try again.',
      e_401: 'The server needs an API key. Add it in Settings.',
      e_429: 'Too many requests. Try again in {n} seconds.',
      e_generic: 'The server returned an error: {msg}',
      disclaimer: 'Tamil AI can be wrong. Check anything important.',
      s_title: 'Settings', s_lang: 'Interface language', s_theme: 'Theme', auto: 'Match system', light: 'Light', dark: 'Dark',
      s_key: 'API key', s_key_hint: 'Only needed if the server was started with an API key. Stored in this browser.',
      s_temp: 'Creativity', s_temp_hint: 'Lower gives steadier answers. Higher gives more varied ones.',
      s_max: 'Longest reply (tokens)', s_system: 'Instructions for every chat',
      s_tools: 'Let Tamil AI use tools', s_tools_hint: 'Calculator, date and time, notes and your documents. Replies arrive all at once.',
      s_json: 'Reply as JSON', s_json_hint: 'Forces the reply to be a valid JSON object.',
      s_docs: 'Your documents', s_docs_btn: 'Add text files', s_docs_hint: 'Added files are searchable by Tamil AI while tools are on. They stay in server memory until it restarts.',
      docs_added: 'Added {n} passages.', docs_failed: 'Could not add {name}.',
      starters: ['தமிழ்நாட்டின் தலைநகரம் எது?', 'Write a Python function that adds two numbers.', '123 × 45 என்ன?']
    },
    ta: {
      new_chat: 'புதிய உரையாடல்', settings: 'அமைப்புகள்', close: 'முடிந்தது', send: 'அனுப்பு', stop: 'நிறுத்து',
      attach: 'படத்தை இணை', remove_image: 'படத்தை நீக்கு', placeholder: 'தமிழிலோ ஆங்கிலத்திலோ கேளுங்கள்',
      message: 'செய்தி', empty_hint: 'தமிழிலோ ஆங்கிலத்திலோ கேளுங்கள்.', copy: 'நகலெடு', copied: 'நகலெடுக்கப்பட்டது',
      retry: 'மீண்டும் முயல்', you: 'நீங்கள் சொன்னது:', assistant: 'Tamil AI சொன்னது:', cut_off: 'நீள வரம்பில் பதில் நின்றுவிட்டது.',
      stopped: 'நிறுத்தப்பட்டது.', tool_used: '{name} பயன்படுத்தப்பட்டது', conversation: 'உரையாடல்',
      e_network: 'சேவையகத்தை அடைய முடியவில்லை. அது இயங்குகிறதா என்று பார்த்து, மீண்டும் முயலுங்கள்.',
      e_401: 'சேவையகத்திற்கு API விசை தேவை. அமைப்புகளில் சேர்க்கவும்.',
      e_429: 'அதிகமான கோரிக்கைகள் வந்துள்ளன. {n} விநாடிகளுக்குப் பிறகு மீண்டும் முயலுங்கள்.',
      e_generic: 'சேவையகம் பிழையைத் தந்தது: {msg}',
      disclaimer: 'Tamil AI தவறாகவும் சொல்லக்கூடும். முக்கியமானவற்றைச் சரிபார்த்துக்கொள்ளுங்கள்.',
      s_title: 'அமைப்புகள்', s_lang: 'இடைமுக மொழி', s_theme: 'தோற்றம்', auto: 'கணினியைப் பின்பற்று', light: 'வெளிச்சம்', dark: 'இருள்',
      s_key: 'API விசை', s_key_hint: 'சேவையகம் API விசையுடன் தொடங்கப்பட்டிருந்தால் மட்டும் தேவை. இந்த உலாவியில் சேமிக்கப்படும்.',
      s_temp: 'படைப்பாற்றல்', s_temp_hint: 'குறைவாக இருந்தால் பதில்கள் நிலையாக இருக்கும். அதிகமாக இருந்தால் பலவிதமாக இருக்கும்.',
      s_max: 'அதிகபட்ச பதில் நீளம் (tokens)', s_system: 'ஒவ்வொரு உரையாடலுக்குமான வழிமுறைகள்',
      s_tools: 'கருவிகளைப் பயன்படுத்த அனுமதி', s_tools_hint: 'கணிப்பான், தேதி நேரம், குறிப்புகள், உங்கள் ஆவணங்கள். பதில் ஒரே நேரத்தில் வரும்.',
      s_json: 'JSON ஆகப் பதில்', s_json_hint: 'பதில் செல்லுபடியாகும் JSON பொருளாகவே இருக்கும்.',
      s_docs: 'உங்கள் ஆவணங்கள்', s_docs_btn: 'உரைக் கோப்புகளைச் சேர்', s_docs_hint: 'கருவிகள் இயக்கத்தில் இருக்கும்போது சேர்த்த கோப்புகளைத் தேட முடியும். சேவையகம் மறுதொடக்கம் ஆகும் வரை நினைவகத்தில் இருக்கும்.',
      docs_added: '{n} பகுதிகள் சேர்க்கப்பட்டன.', docs_failed: '{name} சேர்க்க முடியவில்லை.',
      starters: ['தமிழ்நாட்டின் தலைநகரம் எது?', 'இரண்டு எண்களைக் கூட்டும் Python செயல்பாட்டை எழுது.', '123 × 45 என்ன?']
    }
  };

  var settings = Object.assign({
    lang: 'auto', theme: 'auto', key: '', temperature: 0.7, maxTokens: 256, system: '', tools: false, json: false
  }, store.get('settings', {}));

  function uiLang() {
    if (settings.lang === 'ta' || settings.lang === 'en') return settings.lang;
    return (navigator.language || 'en').toLowerCase().indexOf('ta') === 0 ? 'ta' : 'en';
  }
  function t(key, vars) {
    var s = (STR[uiLang()][key] !== undefined ? STR[uiLang()][key] : STR.en[key]) || key;
    if (vars) for (var k in vars) s = s.split('{' + k + '}').join(vars[k]);
    return s;
  }

  /* ------------------------------------------------------------------ state */
  var messages = store.get('messages', []);   // {role, content, images?, tools?, error?, note?}
  var info = null;
  var busy = false;
  var controller = null;
  var pending = [];                            // attached image data URIs

  /* --------------------------------------------------------------------- UI */
  var thread = $('#thread'), turns = $('#turns'), emptyEl = $('#empty'), promptEl = $('#prompt');

  function applyTheme() {
    if (settings.theme === 'light' || settings.theme === 'dark') document.documentElement.dataset.theme = settings.theme;
    else delete document.documentElement.dataset.theme;
  }

  function applyStrings() {
    var l = uiLang();
    document.documentElement.lang = l;
    $('#new-chat').textContent = t('new_chat');
    $('#open-settings').textContent = t('settings');
    $('#close-settings').textContent = t('close');
    $('#settings-title').textContent = t('s_title');
    $('#send').textContent = t('send');
    $('#stop').textContent = t('stop');
    $('#attach').textContent = t('attach');
    $('#prompt-label').textContent = t('message');
    promptEl.placeholder = t('placeholder');
    $('#empty-hint').textContent = t('empty_hint');
    $('#disclaimer').textContent = t('disclaimer');
    turns.setAttribute('aria-label', t('conversation'));
    document.querySelectorAll('[data-t]').forEach(function (n) { n.textContent = t(n.getAttribute('data-t')); });
    var langSel = $('#s-lang'), themeSel = $('#s-theme');
    langSel.options[0].textContent = t('auto');
    themeSel.options[0].textContent = t('auto'); themeSel.options[1].textContent = t('light'); themeSel.options[2].textContent = t('dark');
    var list = $('#starters');
    list.textContent = '';
    STR[l].starters.forEach(function (text) {
      var li = document.createElement('li'), b = document.createElement('button');
      b.type = 'button'; b.textContent = text;
      b.addEventListener('click', function () { send(text); });
      li.appendChild(b); list.appendChild(li);
    });
  }

  function toast(msg) {
    var el = $('#toast');
    el.textContent = msg; el.classList.add('show');
    clearTimeout(toast.timer);
    toast.timer = setTimeout(function () { el.classList.remove('show'); }, 2200);
  }

  /* -------------------------------------------------- rich text (DOM nodes only) */
  function inline(p, s) {
    var re = /(`[^`\n]+`|\*\*[^*\n]+\*\*)/g, last = 0, m;
    while ((m = re.exec(s))) {
      if (m.index > last) p.appendChild(document.createTextNode(s.slice(last, m.index)));
      var tok = m[0], node;
      if (tok.charAt(0) === '`') { node = document.createElement('code'); node.textContent = tok.slice(1, -1); }
      else { node = document.createElement('strong'); node.textContent = tok.slice(2, -2); }
      p.appendChild(node);
      last = m.index + tok.length;
    }
    if (last < s.length) p.appendChild(document.createTextNode(s.slice(last)));
  }

  function renderRich(container, text) {
    container.textContent = '';
    text.split('```').forEach(function (part, i) {
      if (i % 2 === 1) {
        var nl = part.indexOf('\n'), code = part;
        if (nl >= 0 && /^[\w+#.\-]*$/.test(part.slice(0, nl).trim())) code = part.slice(nl + 1);
        var pre = document.createElement('pre'), c = document.createElement('code');
        c.textContent = code.replace(/\n$/, ''); pre.appendChild(c); container.appendChild(pre);
      } else {
        part.split(/\n{2,}/).forEach(function (par) {
          par = par.replace(/^\n+|\n+$/g, '');
          if (!par) return;
          var p = document.createElement('p'); inline(p, par); container.appendChild(p);
        });
      }
    });
  }

  /* -------------------------------------------------------------- rendering */
  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function copyText(text) {
    function fallback() {
      var ta = document.createElement('textarea'); ta.value = text; ta.className = 'sr';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch (e) { /* ignore */ }
      ta.remove();
    }
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).catch(fallback);
    else fallback();
    toast(t('copied'));
  }

  function buildTurn(m, index) {
    var turn = el('article', 'turn ' + m.role);
    turn.appendChild(el('span', 'sr', m.role === 'user' ? t('you') : t('assistant')));
    var body = el('div', 'body');
    if (m.images && m.images.length) {
      var wrap = el('div', 'attached');
      m.images.forEach(function (src) { var img = el('img'); img.src = src; img.alt = ''; wrap.appendChild(img); });
      body.appendChild(wrap);
    }
    (m.tools || []).forEach(function (call) {
      var d = el('details', 'tool'), s = el('summary', '', t('tool_used', { name: call.name }) + (call.ok ? '' : ' (failed)'));
      d.appendChild(s);
      d.appendChild(el('pre', '', JSON.stringify(call.arguments) + '\n' + call.output));
      body.appendChild(d);
    });
    if (m.role === 'assistant') {
      if (m.content) { var rich = el('div', 'rich'); renderRich(rich, m.content); body.appendChild(rich); }
    } else if (m.content) {
      body.appendChild(el('p', '', m.content));
    }
    if (m.error) body.appendChild(el('p', 'problem', m.error));
    if (m.note) body.appendChild(el('p', 'note', m.note));
    turn.appendChild(body);

    if (m.role === 'assistant' && !m.pending) {
      var bar = el('div', 'turn-tools');
      var copy = el('button', 'btn-text', t('copy')); copy.type = 'button';
      copy.addEventListener('click', function () { copyText(m.content || ''); });
      bar.appendChild(copy);
      if (index === messages.length - 1) {
        var retry = el('button', 'btn-text', t('retry')); retry.type = 'button';
        retry.addEventListener('click', regenerate);
        bar.appendChild(retry);
      }
      body.appendChild(bar);
    }
    return turn;
  }

  function render() {
    turns.textContent = '';
    messages.forEach(function (m, i) { turns.appendChild(buildTurn(m, i)); });
    emptyEl.hidden = messages.length > 0;
    document.getElementById('app').classList.toggle('busy', busy);
    $('#send').disabled = busy;
    $('#new-chat').disabled = busy;
    scrollToEnd(true);
  }

  var stick = true;
  thread.addEventListener('scroll', function () {
    stick = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
  });
  function scrollToEnd(force) {
    if (force || stick) thread.scrollTop = thread.scrollHeight;
  }

  function persist() {
    store.set('messages', messages.filter(function (m) { return !m.pending; }).map(function (m) {
      return { role: m.role, content: m.content, images: m.images, tools: m.tools, error: m.error, note: m.note };
    }));
  }

  /* ------------------------------------------------------------- networking */
  function headers() {
    var h = { 'Content-Type': 'application/json' };
    if (settings.key) h.Authorization = 'Bearer ' + settings.key;
    return h;
  }

  function apiMessages() {
    var out = [];
    if (settings.system.trim()) out.push({ role: 'system', content: settings.system.trim() });
    messages.forEach(function (m) {
      if (m.pending || (m.role === 'assistant' && !m.content && !(m.tools && m.tools.length))) return;
      if (m.role === 'user' && m.images && m.images.length) {
        var parts = m.images.map(function (u) { return { type: 'image_url', image_url: { url: u } }; });
        parts.push({ type: 'text', text: m.content });
        out.push({ role: 'user', content: parts });
      } else {
        out.push({ role: m.role, content: m.content });
      }
    });
    return out;
  }

  function describeError(status, body, retryAfter) {
    if (status === 401) return t('e_401');
    if (status === 429) return t('e_429', { n: retryAfter || '60' });
    var msg = body && body.error && body.error.message ? body.error.message : ('HTTP ' + status);
    return t('e_generic', { msg: msg });
  }

  async function failFrom(res) {
    var body = null;
    try { body = await res.json(); } catch (e) { /* not JSON */ }
    var err = new Error(describeError(res.status, body, res.headers.get('Retry-After')));
    err.status = res.status;
    throw err;
  }

  async function streamChat(target, signal) {
    var res = await fetch('/v1/chat/completions', {
      method: 'POST', headers: headers(), signal: signal,
      body: JSON.stringify({
        model: 'tamil-ai', stream: true, messages: apiMessages(), temperature: settings.temperature,
        max_tokens: settings.maxTokens, response_format: settings.json ? { type: 'json_object' } : undefined
      })
    });
    if (!res.ok) await failFrom(res);
    var reader = res.body.getReader(), dec = new TextDecoder(), buf = '', finish = null, queued = false;
    function paint() {
      queued = false;
      var holder = turns.lastElementChild && turns.lastElementChild.querySelector('.body');
      if (!holder) return;
      var rich = holder.querySelector('.rich');
      if (!rich) { holder.textContent = ''; rich = el('div', 'rich'); holder.appendChild(rich); }
      renderRich(rich, target.content);
      scrollToEnd(false);
    }
    for (;;) {
      var chunk = await reader.read();
      if (chunk.done) break;
      buf += dec.decode(chunk.value, { stream: true });
      var idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        var event = buf.slice(0, idx); buf = buf.slice(idx + 2);
        var lines = event.split('\n');
        for (var i = 0; i < lines.length; i++) {
          if (lines[i].indexOf('data:') !== 0) continue;
          var data = lines[i].slice(5).trim();
          if (data === '[DONE]') return finish;
          var j = JSON.parse(data);
          if (j.error) throw new Error(t('e_generic', { msg: j.error.message }));
          var choice = j.choices && j.choices[0];
          if (!choice) continue;
          if (choice.delta && choice.delta.content) {
            target.content += choice.delta.content;
            if (!queued) { queued = true; requestAnimationFrame(paint); }
          }
          if (choice.finish_reason) finish = choice.finish_reason;
        }
      }
    }
    return finish;
  }

  async function runAgent(target, signal) {
    var res = await fetch('/v1/agent', {
      method: 'POST', headers: headers(), signal: signal,
      body: JSON.stringify({ messages: apiMessages(), max_steps: 6 })
    });
    if (!res.ok) await failFrom(res);
    var j = await res.json();
    target.content = j.answer || '';
    target.tools = (j.tool_calls || []).map(function (c) { return { name: c.name, arguments: c.arguments, output: c.output, ok: c.ok }; });
    return j.finish_reason === 'max_steps' ? 'length' : 'stop';
  }

  async function respond() {
    var target = { role: 'assistant', content: '', pending: true };
    messages.push(target);
    busy = true; controller = new AbortController();
    render();
    var holder = turns.lastElementChild.querySelector('.body');
    var think = el('span', 'thinking');
    think.appendChild(Kolam.kolam(2, Kolam.MINI, { px: 30, line: 1.6, dot: 1.6, cls: 'loop', maxDelay: 0.7 }));
    holder.appendChild(think);
    try {
      var finish = settings.tools ? await runAgent(target, controller.signal) : await streamChat(target, controller.signal);
      if (finish === 'length') target.note = t('cut_off');
    } catch (e) {
      if (e.name === 'AbortError') target.note = t('stopped');
      else target.error = e.status ? e.message : t('e_network');
      if (e.status === 401) openSettings();
    }
    delete target.pending;
    busy = false; controller = null;
    if (!target.content && !target.error && !target.note && !(target.tools && target.tools.length)) target.content = '';
    persist(); render();
    promptEl.focus({ preventScroll: true });
  }

  function send(text) {
    text = (text || '').trim();
    if (busy || (!text && !pending.length)) return;
    messages.push({ role: 'user', content: text, images: pending.length ? pending.slice() : undefined });
    pending = []; renderPreviews();
    promptEl.value = ''; autosize();
    stick = true;
    respond();
  }

  function regenerate() {
    if (busy) return;
    while (messages.length && messages[messages.length - 1].role === 'assistant') messages.pop();
    if (messages.length) respond();
  }

  /* --------------------------------------------------------------- composer */
  function autosize() {
    promptEl.style.height = 'auto';
    promptEl.style.height = Math.min(promptEl.scrollHeight, 192) + 'px';
  }
  promptEl.addEventListener('input', autosize);
  promptEl.addEventListener('keydown', function (e) {
    // Enter sends, Shift+Enter inserts a newline. Never send while an input method (such as a
    // Tamil phonetic keyboard) is still composing: that Enter confirms the composition.
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault(); send(promptEl.value);
    }
  });
  $('#composer').addEventListener('submit', function (e) { e.preventDefault(); send(promptEl.value); });
  $('#stop').addEventListener('click', function () { if (controller) controller.abort(); });
  $('#new-chat').addEventListener('click', function () { messages = []; pending = []; renderPreviews(); persist(); render(); promptEl.focus(); });

  function renderPreviews() {
    var box = $('#previews');
    box.textContent = '';
    pending.forEach(function (src, i) {
      var w = el('div', 'preview'), img = el('img'), b = el('button', '', '×');
      img.src = src; img.alt = '';
      b.type = 'button'; b.setAttribute('aria-label', t('remove_image'));
      b.addEventListener('click', function () { pending.splice(i, 1); renderPreviews(); });
      w.appendChild(img); w.appendChild(b); box.appendChild(w);
    });
  }

  $('#attach').addEventListener('click', function () { $('#file').click(); });
  $('#file').addEventListener('change', function (e) {
    Array.prototype.forEach.call(e.target.files, function (f) {
      var r = new FileReader();
      r.onload = function () { pending.push(r.result); renderPreviews(); };
      r.readAsDataURL(f);
    });
    e.target.value = '';
  });

  /* --------------------------------------------------------------- settings */
  var dlg = $('#settings');
  function openSettings() { if (!dlg.open) dlg.showModal(); }
  $('#open-settings').addEventListener('click', openSettings);
  dlg.addEventListener('click', function (e) { if (e.target === dlg) dlg.close(); });

  function bindSettings() {
    var map = [['#s-lang', 'lang'], ['#s-theme', 'theme'], ['#s-key', 'key'], ['#s-system', 'system']];
    map.forEach(function (p) {
      var n = $(p[0]); n.value = settings[p[1]];
      n.addEventListener('change', function () { settings[p[1]] = n.value; store.set('settings', settings); applyTheme(); applyStrings(); render(); });
    });
    var temp = $('#s-temp'), out = $('#s-temp-out');
    temp.value = settings.temperature; out.textContent = Number(settings.temperature).toFixed(2);
    temp.addEventListener('input', function () { settings.temperature = parseFloat(temp.value); out.textContent = settings.temperature.toFixed(2); store.set('settings', settings); });
    var max = $('#s-max'); max.value = settings.maxTokens;
    max.addEventListener('change', function () { settings.maxTokens = Math.max(16, Math.min(4096, parseInt(max.value, 10) || 256)); max.value = settings.maxTokens; store.set('settings', settings); });
    [['#s-tools', 'tools'], ['#s-json', 'json']].forEach(function (p) {
      var c = $(p[0]); c.checked = !!settings[p[1]];
      c.addEventListener('change', function () { settings[p[1]] = c.checked; store.set('settings', settings); });
    });
    $('#add-docs').addEventListener('click', function () { $('#docs-file').click(); });
    $('#docs-file').addEventListener('change', async function (e) {
      var files = Array.prototype.slice.call(e.target.files); e.target.value = '';
      for (var i = 0; i < files.length; i++) {
        try {
          var text = await files[i].text();
          var res = await fetch('/v1/documents', { method: 'POST', headers: headers(), body: JSON.stringify({ text: text, source: files[i].name }) });
          if (!res.ok) throw new Error('bad status');
          toast(t('docs_added', { n: (await res.json()).chunks_added }));
        } catch (err) { toast(t('docs_failed', { name: files[i].name })); }
      }
    });
  }

  /* ------------------------------------------------------------------- boot */
  async function loadInfo() {
    try {
      var res = await fetch('/v1/models', { headers: headers() });
      if (res.status === 401) { openSettings(); return; }
      if (!res.ok) return;
      info = (await res.json()).data[0].info;
      $('#model-chip').textContent = info.parameters_h + ' parameters, ' + info.context + ' token context';
      $('#attach').hidden = !info.vision;
    } catch (e) { /* offline: the chat itself will report it */ }
  }

  applyTheme(); applyStrings(); bindSettings();
  $('#hero-kolam').appendChild(Kolam.kolam(4, Kolam.HERO, { px: 210, line: 2.2, dot: 2.6, cls: 'draw-once', maxDelay: 0.9 }));
  $('#logo').appendChild(Kolam.kolam(2, Kolam.MINI, { px: 28, line: 1.5, dot: 1.5, maxDelay: 0 }));
  render(); loadInfo();
  promptEl.focus({ preventScroll: true });
})();
