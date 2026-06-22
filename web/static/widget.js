/* Встраиваемый чат-виджет. Подключение одним тегом:
 *   <script src="http://ВАШ_СЕРВЕР/static/widget.js"></script>
 * Виджет сам рисует кнопку и окно чата и общается с бэкендом.
 */
(function () {
  // База API = домен, с которого загружен этот скрипт.
  var base = (function () {
    var s = document.currentScript || document.querySelector('script[src*="widget.js"]');
    try { return new URL(s.src).origin; } catch (e) { return ""; }
  })();

  // Стили виджета.
  var link = document.createElement("link");
  link.rel = "stylesheet";
  link.href = base + "/static/widget.css";
  document.head.appendChild(link);

  // Разметка.
  var launcher = document.createElement("button");
  launcher.className = "rcw-launcher";
  launcher.innerHTML = "&#128172;"; // 💬

  var panel = document.createElement("div");
  panel.className = "rcw-panel";
  panel.innerHTML =
    '<div class="rcw-header"><h3>Document Assistant</h3>' +
    '<p>Upload a PDF and ask questions about it</p></div>' +
    '<div class="rcw-messages"></div>' +
    '<div class="rcw-footer">' +
    '<button class="rcw-attach" title="Прикрепить PDF">&#128206;</button>' +
    '<input type="file" accept="application/pdf,.pdf" hidden>' +
    '<input class="rcw-input" placeholder="Ask a question...">' +
    '<button class="rcw-send">&#10148;</button>' +
    "</div>";

  document.body.appendChild(launcher);
  document.body.appendChild(panel);

  var messages = panel.querySelector(".rcw-messages");
  var fileInput = panel.querySelector('input[type="file"]');
  var attachBtn = panel.querySelector(".rcw-attach");
  var textInput = panel.querySelector(".rcw-input");
  var sendBtn = panel.querySelector(".rcw-send");
  var greeted = false;

  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  // Минимальный markdown: **жирный**.
  function render(s) {
    return esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  }

  function addMsg(text, kind) {
    var el = document.createElement("div");
    el.className = "rcw-msg rcw-" + kind;
    el.innerHTML = kind === "user" ? esc(text) : render(text);
    messages.appendChild(el);
    messages.scrollTop = messages.scrollHeight;
    return el;
  }

  // Ответ-источники: одна строка на цитату — «📄 page N — «цитата»».
  // Номер страницы кликабелен и открывает PDF на этой странице.
  function addCitations(citations) {
    citations.forEach(function (c) {
      var el = document.createElement("div");
      el.className = "rcw-msg rcw-bot rcw-cite-msg";

      var a = document.createElement("a");
      a.className = "rcw-cite";
      a.target = "_blank";
      a.rel = "noopener";
      a.href = base + "/api/pdf#page=" + encodeURIComponent(c.page);
      a.textContent = "📄 page " + c.page;

      var q = document.createElement("span");
      q.className = "rcw-quote";
      q.textContent = " — «" + (c.quote || "") + "»";

      el.appendChild(a);
      el.appendChild(q);
      messages.appendChild(el);
    });
    messages.scrollTop = messages.scrollHeight;
  }

  function addTyping() {
    var el = document.createElement("div");
    el.className = "rcw-msg rcw-bot";
    el.innerHTML = '<span class="rcw-typing"><span></span><span></span><span></span></span>';
    messages.appendChild(el);
    messages.scrollTop = messages.scrollHeight;
    return el;
  }

  function api(path, opts) {
    opts = opts || {};
    opts.credentials = "include"; // нести cookie сессии (в т.ч. cross-origin)
    return fetch(base + path, opts);
  }

  launcher.addEventListener("click", function () {
    panel.classList.toggle("rcw-open");
    if (panel.classList.contains("rcw-open") && !greeted) {
      greeted = true;
      addMsg("Hi! Upload a PDF (📎) and ask me anything about it.", "bot");
    }
  });

  attachBtn.addEventListener("click", function () { fileInput.click(); });

  fileInput.addEventListener("change", function () {
    var f = fileInput.files[0];
    if (!f) return;
    addMsg("📄 " + f.name, "user");
    var status = addMsg("Indexing the document…", "system");
    var fd = new FormData();
    fd.append("file", f);
    api("/api/upload", { method: "POST", body: fd })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (d.ok) {
          status.textContent = "Indexed: " + d.pages + " pages, " + d.chunks + " chunks. Ask away!";
        } else {
          status.textContent = "Error: " + (d.error || "upload failed");
        }
      })
      .catch(function () { status.textContent = "Network error."; });
    fileInput.value = "";
  });

  function send() {
    var q = textInput.value.trim();
    if (!q) return;
    addMsg(q, "user");
    textInput.value = "";
    sendBtn.disabled = true;
    var typing = addTyping();
    api("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q }),
    })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        typing.remove();
        if (!d.ok) {
          addMsg("Error: " + (d.error || "failed"), "bot");
        } else if (d.citations && d.citations.length) {
          // Есть источники — показываем только «страница — цитата».
          addCitations(d.citations);
        } else {
          // Источников нет (не найдено или обычный чат) — обычный текст.
          addMsg(d.answer, "bot");
        }
      })
      .catch(function () { typing.remove(); addMsg("Network error.", "bot"); })
      .finally(function () { sendBtn.disabled = false; });
  }

  sendBtn.addEventListener("click", send);
  textInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter") send();
  });
})();
