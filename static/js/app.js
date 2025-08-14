// Frontend logic for the LegalAI assistant UI (no modal version).
// Persian UI, minimal dependencies.

document.addEventListener('DOMContentLoaded', () => {
  const questionInput = document.getElementById('questionInput');
  const sendBtn = document.getElementById('sendBtn');
  const clearBtn = document.getElementById('clearBtn');

  const answerCard = document.getElementById('answerCard');
  const answerBody = document.getElementById('answerBody');
  const citationCard = document.getElementById('citationCard');
  const citationsList = document.getElementById('citationsList');

  const errorBanner = document.getElementById('errorBanner');
  const spinner = document.getElementById('spinner');

  const copyJsonBtn = document.getElementById('copyJsonBtn');
  const downloadJsonBtn = document.getElementById('downloadJsonBtn');

  let lastResponse = null;

  const setLoading = (v) => {
    if (v) {
      spinner.classList.remove('hidden');
      sendBtn.disabled = true;
      clearBtn.disabled = true;
    } else {
      spinner.classList.add('hidden');
      sendBtn.disabled = false;
      clearBtn.disabled = false;
    }
  };

  const showError = (msg) => {
    errorBanner.textContent = msg || 'خطایی رخ داد.';
    errorBanner.classList.remove('hidden');
  };

  const hideError = () => {
    errorBanner.classList.add('hidden');
    errorBanner.textContent = '';
  };

  const renderAnswer = (text) => {
    answerBody.innerHTML = '';
    const paragraphs = String(text || '').split(/\n{2,}|\r?\n/).filter(Boolean);
    for (const p of paragraphs) {
      const el = document.createElement('p');
      el.textContent = p.trim();
      answerBody.appendChild(el);
    }
    answerCard.classList.remove('hidden');
  };

  const renderCitations = (items) => {
    citationsList.innerHTML = '';
    if (!Array.isArray(items) || items.length === 0) {
      citationCard.classList.add('hidden');
      copyJsonBtn.classList.add('hidden');
      downloadJsonBtn.classList.add('hidden');
      return;
    }
    for (const c of items) {
      const li = document.createElement('li');
      const title = c?.title ? String(c.title) : '—';
      const secType = c?.section_type ? String(c.section_type) : '';
      const art = c?.article_number ? String(c.article_number) : '';
      li.textContent = `${title} — ${secType}${art ? ' ' + art : ''}`;
      citationsList.appendChild(li);
    }
    citationCard.classList.remove('hidden');
    copyJsonBtn.classList.remove('hidden');
    downloadJsonBtn.classList.remove('hidden');
  };

  const resetUI = () => {
    lastResponse = null;
    hideError();
    answerCard.classList.add('hidden');
    citationCard.classList.add('hidden');
    copyJsonBtn.classList.add('hidden');
    downloadJsonBtn.classList.add('hidden');
    answerBody.innerHTML = '';
    citationsList.innerHTML = '';
  };

  const sendQuestion = async () => {
    const q = questionInput.value.trim();
    if (!q) {
      showError('لطفاً متن سؤال را وارد کنید.');
      return;
    }
    hideError();
    resetUI();
    setLoading(true);

    try {
      const res = await fetch('/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: q })
      });

      if (!res.ok) {
        const t = await res.text();
        throw new Error(t || `HTTP ${res.status}`);
      }

      const data = await res.json();
      lastResponse = data;

      renderAnswer(data?.answer_text ?? '');
      renderCitations(data?.citations ?? []);
    } catch (err) {
      showError('عدم دریافت پاسخ از سرور. لطفاً بعداً دوباره تلاش کنید.');
      // در حالت توسعه، می‌توانید err را در کنسول ببینید.
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  // Events
  sendBtn.addEventListener('click', sendQuestion);
  clearBtn.addEventListener('click', () => {
    questionInput.value = '';
    resetUI();
    questionInput.focus();
  });

  // Ctrl+Enter → send
  questionInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      e.preventDefault();
      sendQuestion();
    }
  });

  // JSON helpers
  copyJsonBtn?.addEventListener('click', async () => {
    if (!lastResponse) return;
    const text = JSON.stringify(lastResponse, null, 2);
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // fallback
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
  });

  downloadJsonBtn?.addEventListener('click', () => {
    if (!lastResponse) return;
    const blob = new Blob([JSON.stringify(lastResponse, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'citations.json';
    document.body.appendChild(a);
    a.click();
    URL.revokeObjectURL(url);
    document.body.removeChild(a);
  });
});
