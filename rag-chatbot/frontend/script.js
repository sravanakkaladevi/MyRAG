'use strict';

(() => {
  const STORAGE_KEY = 'rag_chatbot_frontend_state_v1';

  const API_BASE =
    window.location.protocol === 'file:' ||
    (window.location.port && window.location.port !== '8000')
      ? 'http://127.0.0.1:8000'
      : '';

  const DOCUMENT_STATUS_LABELS = {
    no_document: 'No document uploaded',
    pdf_selected: 'PDF selected',
    processing: 'Processing',
    ready: 'Ready',
  };

  const state = {
    conversations: [],
    activeConversationId: null,
    selectedFile: null,
    documentStatus: 'no_document',
    isSidebarCollapsed: false,
    isLoadingResponse: false,
  };

  const el = {
    appShell: document.getElementById('appShell'),
    sidebarBackdrop: document.getElementById('sidebarBackdrop'),
    collapseSidebarBtn: document.getElementById('collapseSidebarBtn'),
    expandSidebarBtn: document.getElementById('expandSidebarBtn'),
    mobileMenuBtn: document.getElementById('mobileMenuBtn'),
    newChatBtn: document.getElementById('newChatBtn'),
    clearAllChatsBtn: document.getElementById('clearAllChatsBtn'),
    conversationList: document.getElementById('conversationList'),
    conversationEmpty: document.getElementById('conversationEmpty'),
    activeChatTitle: document.getElementById('activeChatTitle'),
    backendStatusPill: document.getElementById('backendStatusPill'),
    lastQuerySpeedPill: document.getElementById('lastQuerySpeedPill'),

    docStatusBadge: document.getElementById('docStatusBadge'),
    docStatusText: document.getElementById('docStatusText'),

    dropTargetArea: document.getElementById('dropTargetArea'),
    dropOverlay: document.getElementById('dropOverlay'),
    pdfDropzone: document.getElementById('pdfDropzone'),
    attachPdfBtn: document.getElementById('attachPdfBtn'),
    pdfFileInput: document.getElementById('pdfFileInput'),
    filePreviewCard: document.getElementById('filePreviewCard'),
    selectedFileName: document.getElementById('selectedFileName'),
    selectedFileSize: document.getElementById('selectedFileSize'),
    filePreviewNote: document.getElementById('filePreviewNote'),
    removeFileBtn: document.getElementById('removeFileBtn'),
    uploadProgressWrap: document.getElementById('uploadProgressWrap'),
    uploadProgressBar: document.getElementById('uploadProgressBar'),
    uploadProgressFill: document.getElementById('uploadProgressFill'),
    uploadProgressText: document.getElementById('uploadProgressText'),
    uploadError: document.getElementById('uploadError'),

    chatWorkspace: document.getElementById('chatWorkspace'),
    welcomeScreen: document.getElementById('welcomeScreen'),
    suggestionGrid: document.getElementById('suggestionGrid'),
    chatMessages: document.getElementById('chatMessages'),
    chatForm: document.getElementById('chatForm'),
    chatInput: document.getElementById('chatInput'),
    sendBtn: document.getElementById('sendBtn'),

    openSettingsBtn: document.getElementById('openSettingsBtn'),
    topbarSettingsBtn: document.getElementById('topbarSettingsBtn'),
    settingsModal: document.getElementById('settingsModal'),
    closeSettingsBtn: document.getElementById('closeSettingsBtn'),

    sidebarModelLabel: document.getElementById('sidebarModelLabel'),
    modeOllamaBtn: document.getElementById('modeOllamaBtn'),
    modeApiBtn: document.getElementById('modeApiBtn'),
    ollamaPanel: document.getElementById('ollamaPanel'),
    apiPanel: document.getElementById('apiPanel'),
    ollamaModelInput: document.getElementById('ollamaModelInput'),
    saveOllamaBtn: document.getElementById('saveOllamaBtn'),
    savedKeyCard: document.getElementById('savedKeyCard'),
    savedKeyProvider: document.getElementById('savedKeyProvider'),
    savedKeyMask: document.getElementById('savedKeyMask'),
    removeApiKeyBtn: document.getElementById('removeApiKeyBtn'),
    apiModelSelect: document.getElementById('apiModelSelect'),
    refreshModelsBtn: document.getElementById('refreshModelsBtn'),
    apiKeyForm: document.getElementById('apiKeyForm'),
    apiKeyInput: document.getElementById('apiKeyInput'),
    platformOverrideSelect: document.getElementById('platformOverrideSelect'),
    saveApiKeyBtn: document.getElementById('saveApiKeyBtn'),
    providerFeedback: document.getElementById('providerFeedback'),
  };

  function generateId(prefix = 'id') {
    return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
  }

  function formatTimestamp(date = new Date()) {
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function formatFileSize(bytes) {
    if (typeof bytes !== 'number' || Number.isNaN(bytes)) return '';
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function loadPersistedState() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed.conversations)) state.conversations = parsed.conversations;
      if (typeof parsed.activeConversationId === 'string') {
        state.activeConversationId = parsed.activeConversationId;
      }
      if (typeof parsed.isSidebarCollapsed === 'boolean') {
        state.isSidebarCollapsed = parsed.isSidebarCollapsed;
      }
    } catch {
      // Ignore storage errors
    }
  }

  function savePersistedState() {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          conversations: state.conversations,
          activeConversationId: state.activeConversationId,
          isSidebarCollapsed: state.isSidebarCollapsed,
        })
      );
    } catch {
      // Ignore storage errors
    }
  }

  function getActiveConversation() {
    return state.conversations.find((c) => c.id === state.activeConversationId) || null;
  }

  function autoResizeTextarea() {
    el.chatInput.style.height = 'auto';
    el.chatInput.style.height = `${Math.min(el.chatInput.scrollHeight, 140)}px`;
  }

  function updateSendButtonState() {
    const hasText = el.chatInput.value.trim().length > 0;
    el.sendBtn.disabled = !hasText || state.isLoadingResponse;
  }

  function scrollChatToBottom() {
    el.chatWorkspace.scrollTo({ top: el.chatWorkspace.scrollHeight, behavior: 'smooth' });
  }

  /* --------------------------------------------------------------------------
     Backend Health
     -------------------------------------------------------------------------- */

  function setBackendStatusPill(text, mode) {
    if (!el.backendStatusPill) return;
    el.backendStatusPill.textContent = text;
    el.backendStatusPill.classList.remove('is-online', 'is-offline');
    if (mode === 'online') el.backendStatusPill.classList.add('is-online');
    if (mode === 'offline') el.backendStatusPill.classList.add('is-offline');
  }

  function setProviderFeedback(message, type = 'success') {
    if (!el.providerFeedback) return;
    if (!message) {
      el.providerFeedback.textContent = '';
      el.providerFeedback.hidden = true;
      el.providerFeedback.classList.remove('is-success', 'is-error', 'is-warning');
      return;
    }
    el.providerFeedback.textContent = message;
    el.providerFeedback.classList.remove('is-success', 'is-error', 'is-warning');
    el.providerFeedback.classList.add(`is-${type}`);
    el.providerFeedback.hidden = false;
  }

  function setActiveModeTab(mode) {
    const isApi = mode === 'api';
    el.modeOllamaBtn.classList.toggle('is-active', !isApi);
    el.modeOllamaBtn.setAttribute('aria-selected', String(!isApi));
    el.modeApiBtn.classList.toggle('is-active', isApi);
    el.modeApiBtn.setAttribute('aria-selected', String(isApi));
    el.ollamaPanel.hidden = isApi;
    el.apiPanel.hidden = !isApi;
  }

  function applyProviderStatus(providerData, ollamaData = null) {
    if (!providerData) return;
    state.provider = providerData;

    const mode = providerData.mode === 'api' && providerData.api && providerData.api.has_key ? 'api' : 'ollama';
    setActiveModeTab(mode);

    if (el.ollamaModelInput && providerData.ollama_model) {
      el.ollamaModelInput.value = providerData.ollama_model;
    }

    const apiInfo = providerData.api || {};
    if (apiInfo.has_key) {
      el.savedKeyCard.hidden = false;
      el.savedKeyProvider.textContent = `${apiInfo.provider_name || 'API Provider'} (Stored Locally)`;
      el.savedKeyMask.textContent = `Key: ${apiInfo.masked_key || '••••••••'}`;

      const models = Array.isArray(apiInfo.recorded_models) ? apiInfo.recorded_models : [];
      el.apiModelSelect.innerHTML = '';
      models.forEach((modelName) => {
        const opt = document.createElement('option');
        opt.value = modelName;
        opt.textContent = modelName;
        if (modelName === apiInfo.model) opt.selected = true;
        el.apiModelSelect.appendChild(opt);
      });
    } else {
      el.savedKeyCard.hidden = true;
      el.apiModelSelect.innerHTML = '';
    }

    if (mode === 'api') {
      if (el.sidebarModelLabel) {
        el.sidebarModelLabel.textContent = apiInfo.model || apiInfo.provider_name || 'API';
      }
      setBackendStatusPill(`${apiInfo.provider_name || 'API'} Ready`, 'online');
    } else {
      if (el.sidebarModelLabel) {
        el.sidebarModelLabel.textContent = providerData.ollama_model || 'llama3.2:3b';
      }
      if (ollamaData) {
        if (ollamaData.connected && ollamaData.model_available) {
          setBackendStatusPill('Ollama Ready', 'online');
        } else if (ollamaData.connected) {
          setBackendStatusPill('Model Missing', 'offline');
        } else {
          setBackendStatusPill('Ollama Offline', 'offline');
        }
      }
    }
  }

  async function fetchBackendHealth() {
    try {
      const response = await fetch(`${API_BASE}/api/health`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();

      state.lastOllamaStatus = data.ollama || null;
      if (data.provider) {
        applyProviderStatus(data.provider, data.ollama || null);
      } else if (data.ollama && data.ollama.connected && data.ollama.model_available) {
        setBackendStatusPill('Ollama Ready', 'online');
      } else if (data.ollama && data.ollama.connected) {
        setBackendStatusPill('Model Missing', 'offline');
      } else {
        setBackendStatusPill('Ollama Offline', 'offline');
      }

      if (data.indexed_document && data.indexed_document.filename) {
        const doc = data.indexed_document;
        state.selectedFile = {
          name: doc.filename,
          size: doc.size_bytes || 0,
          total_pages: doc.total_pages,
          chunks: doc.chunks,
        };
        el.selectedFileName.textContent = doc.filename;
        el.selectedFileSize.textContent = doc.size_bytes
          ? formatFileSize(doc.size_bytes)
          : `${doc.chunks || 0} chunks`;
        el.filePreviewCard.hidden = false;
        el.uploadProgressWrap.hidden = true;
        const speedNote = doc.processing_sec ? ` in ${doc.processing_sec}s` : '';
        el.filePreviewNote.textContent = doc.total_pages
          ? `· ${doc.total_pages} pages, ${doc.chunks} chunks${speedNote}`
          : `· ${doc.chunks || 0} chunks ready`;
        setDocumentStatus('ready');
      }
    } catch {
      setBackendStatusPill('Backend Offline', 'offline');
    }
  }

  /* --------------------------------------------------------------------------
     Sidebar & Modal
     -------------------------------------------------------------------------- */

  function applySidebarState() {
    el.appShell.classList.toggle('sidebar-collapsed', state.isSidebarCollapsed);
  }

  function setMobileSidebarOpen(isOpen) {
    el.appShell.classList.toggle('mobile-sidebar-open', isOpen);
    el.mobileMenuBtn.setAttribute('aria-expanded', String(isOpen));
  }

  function openSettingsModal() {
    setProviderFeedback('');
    el.apiKeyInput.value = '';
    el.settingsModal.hidden = false;
    el.closeSettingsBtn.focus();
  }

  function closeSettingsModal() {
    el.settingsModal.hidden = true;
  }

  /* --------------------------------------------------------------------------
     Document Upload & Status
     -------------------------------------------------------------------------- */

  function setDocumentStatus(statusKey) {
    state.documentStatus = statusKey;
    el.docStatusBadge.dataset.status = statusKey;
    el.docStatusText.textContent = DOCUMENT_STATUS_LABELS[statusKey] || DOCUMENT_STATUS_LABELS.no_document;
  }

  function setUploadProgress(percent) {
    const clamped = Math.max(0, Math.min(100, Math.round(percent)));
    el.uploadProgressFill.style.width = `${clamped}%`;
    el.uploadProgressBar.setAttribute('aria-valuenow', String(clamped));
    el.uploadProgressText.textContent = `${clamped}%`;
  }

  function showUploadError(message) {
    el.uploadError.textContent = message;
    el.uploadError.hidden = false;
  }

  function clearUploadError() {
    el.uploadError.textContent = '';
    el.uploadError.hidden = true;
  }

  function isPdfFile(file) {
    if (!file) return false;
    const hasPdfExtension = file.name.toLowerCase().endsWith('.pdf');
    const hasPdfMime = file.type === 'application/pdf' || file.type === '';
    return hasPdfExtension && hasPdfMime;
  }

  function handleFilesSelection(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    if (files.length === 1) {
      handleFileSelection(files[0]);
      return;
    }

    clearUploadError();
    const invalid = files.find((f) => !isPdfFile(f));
    if (invalid) {
      showUploadError(`Invalid file type: ${invalid.name}. Please select only PDF (.pdf) documents.`);
      el.pdfFileInput.value = '';
      return;
    }

    const totalSize = files.reduce((sum, f) => sum + f.size, 0);
    state.selectedFile = { name: `${files.length} PDFs`, size: totalSize };
    el.selectedFileName.textContent = `${files.length} PDFs selected`;
    el.selectedFileSize.textContent = formatFileSize(totalSize);
    el.filePreviewNote.textContent = '· Uploading...';
    el.filePreviewCard.hidden = false;
    el.uploadProgressWrap.hidden = false;
    setUploadProgress(0);
    setDocumentStatus('pdf_selected');

    const formData = new FormData();
    files.forEach((f) => formData.append('files', f));

    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/api/upload-multiple`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        const pct = (event.loaded / event.total) * 100;
        setUploadProgress(pct);
        if (pct >= 100) {
          setDocumentStatus('processing');
          el.filePreviewNote.textContent = '· Extracting & embedding...';
        }
      }
    };

    xhr.onload = () => {
      el.uploadProgressWrap.hidden = true;
      let payload = {};
      try {
        payload = JSON.parse(xhr.responseText || '{}');
      } catch {
        payload = {};
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        const docs = Array.isArray(payload.documents) ? payload.documents : [];
        const totalChunks = docs.reduce((acc, d) => acc + (d.chunks || 0), 0);
        const totalPages = docs.reduce((acc, d) => acc + (d.total_pages || 0), 0);
        el.selectedFileName.textContent =
          docs.length > 1 ? `${docs.length} PDFs indexed` : (docs[0]?.filename || `${files.length} PDFs`);
        el.filePreviewNote.textContent = `· ${totalPages} pages, ${totalChunks} chunks ready`;
        setDocumentStatus('ready');
      } else {
        showUploadError(payload.detail || `Upload failed (HTTP ${xhr.status}).`);
        setDocumentStatus('no_document');
        el.filePreviewCard.hidden = true;
      }
    };

    xhr.onerror = () => {
      el.uploadProgressWrap.hidden = true;
      showUploadError('Network error while uploading PDFs.');
      setDocumentStatus('no_document');
      el.filePreviewCard.hidden = true;
    };

    xhr.send(formData);
  }

  function handleFileSelection(file) {
    clearUploadError();

    if (!isPdfFile(file)) {
      showUploadError('Invalid file type. Please select a valid PDF (.pdf) document.');
      el.pdfFileInput.value = '';
      return;
    }

    state.selectedFile = { name: file.name, size: file.size };
    el.selectedFileName.textContent = file.name;
    el.selectedFileSize.textContent = formatFileSize(file.size);
    el.filePreviewNote.textContent = '· Uploading...';
    el.filePreviewCard.hidden = false;
    el.uploadProgressWrap.hidden = false;
    setUploadProgress(0);
    setDocumentStatus('pdf_selected');

    const formData = new FormData();
    formData.append('file', file);

    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/api/upload`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        const pct = (event.loaded / event.total) * 100;
        setUploadProgress(pct);
        if (pct >= 100) {
          setDocumentStatus('processing');
          el.filePreviewNote.textContent = '· Extracting & embedding...';
        }
      }
    };

    xhr.upload.onload = () => {
      setUploadProgress(100);
      setDocumentStatus('processing');
      el.filePreviewNote.textContent = '· Extracting & embedding...';
    };

    xhr.onload = () => {
      let payload = {};
      try {
        payload = JSON.parse(xhr.responseText || '{}');
      } catch {
        payload = {};
      }

      if (xhr.status >= 200 && xhr.status < 300) {
        const doc = payload.document || {};
        state.selectedFile = {
          name: doc.filename || file.name,
          size: doc.size_bytes || file.size,
          total_pages: doc.total_pages,
          chunks: doc.chunks,
        };
        setDocumentStatus('ready');
        el.uploadProgressWrap.hidden = true;
        const speedNote = doc.processing_sec ? ` in ${doc.processing_sec}s` : '';
        el.filePreviewNote.textContent = `· ${doc.total_pages || '?'} pages, ${doc.chunks || '?'} chunks${speedNote}`;
        return;
      }

      showUploadError(payload.detail || `Upload failed (HTTP ${xhr.status}).`);
      state.selectedFile = null;
      el.pdfFileInput.value = '';
      el.filePreviewCard.hidden = true;
      setUploadProgress(0);
      setDocumentStatus('no_document');
    };

    xhr.onerror = () => {
      showUploadError('Cannot connect to the FastAPI backend on port 8000.');
      state.selectedFile = null;
      el.pdfFileInput.value = '';
      el.filePreviewCard.hidden = true;
      setUploadProgress(0);
      setDocumentStatus('no_document');
    };

    xhr.send(formData);
  }

  async function removeSelectedFile() {
    clearUploadError();
    try {
      await fetch(`${API_BASE}/api/document`, { method: 'DELETE' });
    } catch {
      // Reset local UI cleanly even if backend is offline
    }
    state.selectedFile = null;
    el.pdfFileInput.value = '';
    el.filePreviewCard.hidden = true;
    setUploadProgress(0);
    setDocumentStatus('no_document');
  }

  /* --------------------------------------------------------------------------
     Conversations (Create, Switch, Delete, Clear All)
     -------------------------------------------------------------------------- */

  function deleteConversation(conversationId) {
    const idx = state.conversations.findIndex((c) => c.id === conversationId);
    if (idx === -1) return;
    state.conversations.splice(idx, 1);

    if (state.activeConversationId === conversationId) {
      state.activeConversationId = state.conversations[0] ? state.conversations[0].id : null;
    }

    savePersistedState();
    renderConversations();
    renderActiveChat();
  }

  function clearAllConversations() {
    state.conversations = [];
    state.activeConversationId = null;
    savePersistedState();
    renderConversations();
    renderActiveChat();
  }

  function renderConversations() {
    el.conversationList.innerHTML = '';
    const hasConversations = state.conversations.length > 0;
    el.conversationEmpty.hidden = hasConversations;
    el.clearAllChatsBtn.hidden = !hasConversations;

    state.conversations.forEach((conv) => {
      const li = document.createElement('li');
      li.className = 'conversation-row';
      if (conv.id === state.activeConversationId) {
        li.classList.add('is-active');
      }

      const selectBtn = document.createElement('button');
      selectBtn.type = 'button';
      selectBtn.className = 'conversation-item';
      const titleSpan = document.createElement('span');
      titleSpan.className = 'conversation-item-title';
      titleSpan.textContent = conv.title;
      selectBtn.appendChild(titleSpan);

      selectBtn.addEventListener('click', () => {
        selectConversation(conv.id);
        setMobileSidebarOpen(false);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn-delete-chat';
      delBtn.setAttribute('aria-label', `Delete chat "${conv.title}"`);
      delBtn.title = 'Delete chat';
      delBtn.innerHTML = `
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M3 6h18" />
          <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
          <path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
        </svg>
      `;
      delBtn.addEventListener('click', (event) => {
        event.stopPropagation();
        deleteConversation(conv.id);
      });

      li.appendChild(selectBtn);
      li.appendChild(delBtn);
      el.conversationList.appendChild(li);
    });
  }

  function renderSafeMarkdown(text) {
    if (window.marked && window.DOMPurify) {
      const rawHtml = window.marked.parse(text, { breaks: true, gfm: true });
      return window.DOMPurify.sanitize(rawHtml);
    }
    return null;
  }

  function updateLastQuerySpeed(metrics) {
    if (!el.lastQuerySpeedPill || !metrics || typeof metrics.total_sec !== 'number') return;
    el.lastQuerySpeedPill.textContent = `${metrics.total_sec}s`;
    el.lastQuerySpeedPill.hidden = false;
  }

  function createMetricsStrip(metrics) {
    if (!metrics || typeof metrics.total_sec !== 'number') return null;
    const strip = document.createElement('div');
    strip.className = 'message-metrics';

    const items = [
      { label: `${metrics.total_sec}s total`, primary: true },
      { label: `Retrieval ${metrics.retrieval_ms}ms` },
      { label: `LLM ${(metrics.llm_ms / 1000).toFixed(2)}s` },
      { label: `${metrics.chunks_retrieved ?? 0} chunks` },
    ];
    if (typeof metrics.tokens_per_sec === 'number') {
      items.push({ label: `${metrics.tokens_per_sec} tok/s` });
    }

    items.forEach((item) => {
      const chip = document.createElement('span');
      chip.className = item.primary ? 'metric-chip is-primary' : 'metric-chip';
      chip.textContent = item.label;
      strip.appendChild(chip);
    });
    return strip;
  }

  function createMessageElement(message) {
    const row = document.createElement('article');
    row.className = `message-row ${message.role === 'user' ? 'is-user' : 'is-assistant'}`;

    if (message.role === 'assistant') {
      const avatar = document.createElement('div');
      avatar.className = 'message-avatar';
      avatar.textContent = 'AI';
      avatar.setAttribute('aria-hidden', 'true');
      row.appendChild(avatar);
    }

    const wrap = document.createElement('div');
    wrap.className = 'message-bubble-wrap';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';

    if (message.role === 'assistant') {
      const html = renderSafeMarkdown(message.text);
      if (html !== null) {
        const mdContainer = document.createElement('div');
        mdContainer.className = 'message-markdown';
        mdContainer.innerHTML = html;
        bubble.appendChild(mdContainer);
      } else {
        bubble.textContent = message.text;
      }

      const metricsStrip = createMetricsStrip(message.metrics);
      if (metricsStrip) bubble.appendChild(metricsStrip);

      if (Array.isArray(message.sources) && message.sources.length > 0) {
        const details = document.createElement('details');
        details.className = 'sources-details';

        const summary = document.createElement('summary');
        summary.className = 'sources-summary';
        summary.textContent = `Sources (${message.sources.map((s) => `Page ${s.page}`).join(', ')})`;
        details.appendChild(summary);

        const list = document.createElement('ul');
        list.className = 'sources-list';
        message.sources.forEach((src) => {
          const item = document.createElement('li');
          item.className = 'source-item';
          const title = document.createElement('strong');
          title.textContent = `${src.source} — Page ${src.page}: `;
          item.appendChild(title);
          item.appendChild(document.createTextNode(src.snippet || ''));
          list.appendChild(item);
        });
        details.appendChild(list);
        bubble.appendChild(details);
      }
    } else {
      bubble.textContent = message.text;
    }

    wrap.appendChild(bubble);

    const meta = document.createElement('div');
    meta.className = 'message-meta';
    const time = document.createElement('span');
    time.textContent = message.timestamp;
    meta.appendChild(time);

    if (message.role === 'assistant') {
      const copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.className = 'btn-copy-msg';
      copyBtn.setAttribute('aria-label', 'Copy response');
      copyBtn.innerHTML = `
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
        </svg>
        <span>Copy</span>
      `;
      copyBtn.addEventListener('click', () => copyMessageText(message.text, copyBtn));
      meta.appendChild(copyBtn);
    }

    wrap.appendChild(meta);
    row.appendChild(wrap);
    return row;
  }

  function createLoadingElement() {
    const row = document.createElement('div');
    row.className = 'message-row is-assistant';
    row.id = 'loadingMessageRow';
    row.innerHTML = `
      <div class="message-avatar" aria-hidden="true">AI</div>
      <div class="message-bubble-wrap">
        <div class="message-bubble" aria-label="Generating response">
          <span class="typing-indicator">
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
            <span class="typing-dot"></span>
          </span>
        </div>
      </div>
    `;
    return row;
  }

  function renderActiveChat() {
    const active = getActiveConversation();
    el.chatMessages.innerHTML = '';

    if (!active || active.messages.length === 0) {
      el.activeChatTitle.textContent = 'New chat';
      el.welcomeScreen.hidden = false;
      el.chatMessages.hidden = true;
      return;
    }

    el.activeChatTitle.textContent = active.title;
    el.welcomeScreen.hidden = true;
    el.chatMessages.hidden = false;

    active.messages.forEach((msg) => {
      el.chatMessages.appendChild(createMessageElement(msg));
    });

    if (state.isLoadingResponse) {
      el.chatMessages.appendChild(createLoadingElement());
    }

    scrollChatToBottom();
  }

  function startNewChat() {
    state.activeConversationId = null;
    savePersistedState();
    renderConversations();
    renderActiveChat();
    setMobileSidebarOpen(false);
    el.chatInput.focus();
  }

  function selectConversation(conversationId) {
    state.activeConversationId = conversationId;
    savePersistedState();
    renderConversations();
    renderActiveChat();
  }

  async function copyMessageText(text, buttonEl) {
    const labelSpan = buttonEl.querySelector('span');
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const temp = document.createElement('textarea');
        temp.value = text;
        temp.style.position = 'fixed';
        temp.style.opacity = '0';
        document.body.appendChild(temp);
        temp.select();
        document.execCommand('copy');
        document.body.removeChild(temp);
      }
      buttonEl.classList.add('is-copied');
      if (labelSpan) labelSpan.textContent = 'Copied';
      setTimeout(() => {
        buttonEl.classList.remove('is-copied');
        if (labelSpan) labelSpan.textContent = 'Copy';
      }, 1800);
    } catch {
      if (labelSpan) labelSpan.textContent = 'Failed';
    }
  }

  async function sendMessage(rawText) {
    const text = rawText.trim();
    if (!text || state.isLoadingResponse) return;

    let conv = getActiveConversation();
    if (!conv) {
      conv = {
        id: generateId('chat'),
        title: text.length > 42 ? `${text.slice(0, 42)}...` : text,
        createdAt: new Date().toISOString(),
        messages: [],
      };
      state.conversations.unshift(conv);
      state.activeConversationId = conv.id;
    }

    conv.messages.push({
      id: generateId('msg'),
      role: 'user',
      text,
      timestamp: formatTimestamp(),
    });

    el.chatInput.value = '';
    autoResizeTextarea();
    state.isLoadingResponse = true;
    updateSendButtonState();
    savePersistedState();
    renderConversations();
    renderActiveChat();

    const historyPayload = conv.messages
      .slice(-7, -1)
      .filter((m) => (m.role === 'user' || m.role === 'assistant') && m.text)
      .map((m) => ({ role: m.role, content: m.text }));

    const assistantMsg = {
      id: generateId('msg'),
      role: 'assistant',
      text: '',
      sources: [],
      metrics: null,
      timestamp: formatTimestamp(),
    };

    try {
      const response = await fetch(`${API_BASE}/api/chat/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: text, history: historyPayload }),
      });

      if (!response.ok || !response.body) {
        const errPayload = await response.json().catch(() => ({}));
        throw new Error(errPayload.detail || `Request failed (HTTP ${response.status}).`);
      }

      conv.messages.push(assistantMsg);
      state.isLoadingResponse = false;
      renderActiveChat();

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) continue;
          let evt = null;
          try {
            evt = JSON.parse(trimmed.slice(5).trim());
          } catch {
            continue;
          }
          if (evt.type === 'sources') {
            assistantMsg.sources = Array.isArray(evt.sources) ? evt.sources : [];
          } else if (evt.type === 'token') {
            assistantMsg.text += evt.content || '';
            renderActiveChat();
          } else if (evt.type === 'done') {
            assistantMsg.metrics = evt.metrics || null;
            updateLastQuerySpeed(evt.metrics);
            renderActiveChat();
          } else if (evt.type === 'error') {
            throw new Error(evt.detail || 'Streaming error.');
          }
        }
      }

      if (!assistantMsg.text.trim()) {
        assistantMsg.text = 'No response received.';
      }
    } catch (error) {
      const message =
        error instanceof TypeError
          ? 'Could not reach the FastAPI backend on port 8000.'
          : error.message || 'An unexpected error occurred.';

      if (!conv.messages.includes(assistantMsg)) {
        conv.messages.push({
          id: generateId('msg'),
          role: 'assistant',
          text: `Error: ${message}`,
          timestamp: formatTimestamp(),
        });
      } else if (!assistantMsg.text) {
        assistantMsg.text = `Error: ${message}`;
      }
    } finally {
      state.isLoadingResponse = false;
      updateSendButtonState();
      savePersistedState();
      renderActiveChat();
    }
  }

  /* --------------------------------------------------------------------------
     Event Listeners
     -------------------------------------------------------------------------- */

  function bindEvents() {
    el.collapseSidebarBtn.addEventListener('click', () => {
      state.isSidebarCollapsed = true;
      applySidebarState();
      savePersistedState();
    });

    el.expandSidebarBtn.addEventListener('click', () => {
      state.isSidebarCollapsed = false;
      applySidebarState();
      savePersistedState();
    });

    el.mobileMenuBtn.addEventListener('click', () => {
      const isOpen = el.appShell.classList.contains('mobile-sidebar-open');
      setMobileSidebarOpen(!isOpen);
    });

    el.sidebarBackdrop.addEventListener('click', () => setMobileSidebarOpen(false));
    el.newChatBtn.addEventListener('click', startNewChat);
    el.clearAllChatsBtn.addEventListener('click', clearAllConversations);

    // PDF selection & drag-and-drop across workspace
    el.pdfDropzone.addEventListener('click', () => el.pdfFileInput.click());
    el.attachPdfBtn.addEventListener('click', () => el.pdfFileInput.click());
    el.pdfDropzone.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        el.pdfFileInput.click();
      }
    });

    el.pdfFileInput.addEventListener('change', (event) => {
      if (event.target.files && event.target.files.length > 0) {
        handleFilesSelection(event.target.files);
      }
    });

    let dragDepth = 0;
    el.dropTargetArea.addEventListener('dragenter', (event) => {
      if (event.dataTransfer && Array.from(event.dataTransfer.types).includes('Files')) {
        dragDepth += 1;
        el.dropOverlay.hidden = false;
      }
    });

    el.dropTargetArea.addEventListener('dragover', (event) => {
      event.preventDefault();
    });

    el.dropTargetArea.addEventListener('dragleave', () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) el.dropOverlay.hidden = true;
    });

    el.dropTargetArea.addEventListener('drop', (event) => {
      event.preventDefault();
      dragDepth = 0;
      el.dropOverlay.hidden = true;
      if (event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length > 0) {
        handleFilesSelection(event.dataTransfer.files);
      }
    });

    el.removeFileBtn.addEventListener('click', removeSelectedFile);

    el.suggestionGrid.addEventListener('click', (event) => {
      const card = event.target.closest('.suggestion-card');
      if (!card) return;
      el.chatInput.value = card.dataset.prompt || '';
      autoResizeTextarea();
      updateSendButtonState();
      el.chatInput.focus();
    });

    el.chatInput.addEventListener('input', () => {
      autoResizeTextarea();
      updateSendButtonState();
    });

    el.chatInput.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        if (!el.sendBtn.disabled) sendMessage(el.chatInput.value);
      }
    });

    el.chatForm.addEventListener('submit', (event) => {
      event.preventDefault();
      sendMessage(el.chatInput.value);
    });

    el.openSettingsBtn.addEventListener('click', () => {
      setMobileSidebarOpen(false);
      openSettingsModal();
    });
    el.topbarSettingsBtn.addEventListener('click', openSettingsModal);
    el.closeSettingsBtn.addEventListener('click', closeSettingsModal);
    el.settingsModal.addEventListener('click', (event) => {
      if (event.target === el.settingsModal) closeSettingsModal();
    });

    el.modeOllamaBtn.addEventListener('click', async () => {
      setProviderFeedback('');
      setActiveModeTab('ollama');
      if (state.provider && state.provider.mode === 'api') {
        try {
          const resp = await fetch(`${API_BASE}/api/provider/mode`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'ollama' }),
          });
          const data = await resp.json();
          if (resp.ok) {
            applyProviderStatus(data, state.lastOllamaStatus);
            fetchBackendHealth();
          }
        } catch {
          // Ignore network error on tab switch
        }
      }
    });

    el.modeApiBtn.addEventListener('click', async () => {
      setProviderFeedback('');
      setActiveModeTab('api');
      if (state.provider && state.provider.api && state.provider.api.has_key && state.provider.mode !== 'api') {
        try {
          const resp = await fetch(`${API_BASE}/api/provider/mode`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'api' }),
          });
          const data = await resp.json();
          if (resp.ok) {
            applyProviderStatus(data, state.lastOllamaStatus);
            setProviderFeedback(`Switched to ${data.api.provider_name} (${data.api.model}).`, 'success');
          }
        } catch {
          // Ignore
        }
      }
    });

    el.saveOllamaBtn.addEventListener('click', async () => {
      setProviderFeedback('');
      const ollamaModel = (el.ollamaModelInput.value || '').trim() || 'llama3.2:3b';
      el.saveOllamaBtn.disabled = true;
      try {
        const resp = await fetch(`${API_BASE}/api/provider/mode`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: 'ollama', ollama_model: ollamaModel }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || 'Failed to update Ollama settings.');
        await fetchBackendHealth();
        setProviderFeedback(`Using Local Ollama (${ollamaModel}).`, 'success');
      } catch (err) {
        setProviderFeedback(err.message || 'Failed to save Ollama settings.', 'error');
      } finally {
        el.saveOllamaBtn.disabled = false;
      }
    });

    el.apiKeyForm.addEventListener('submit', async (event) => {
      event.preventDefault();
      setProviderFeedback('');
      const rawKey = (el.apiKeyInput.value || '').trim();
      if (!rawKey) {
        setProviderFeedback('Please paste an API key first.', 'error');
        return;
      }

      const providerOverride = el.platformOverrideSelect.value;
      el.saveApiKeyBtn.disabled = true;
      el.saveApiKeyBtn.textContent = 'Detecting...';
      try {
        const resp = await fetch(`${API_BASE}/api/provider/api-key`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            api_key: rawKey,
            provider: providerOverride === 'auto' ? null : providerOverride,
            activate: true,
          }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || 'Could not save API key.');

        el.apiKeyInput.value = '';
        el.platformOverrideSelect.value = 'auto';
        applyProviderStatus(data, state.lastOllamaStatus);
        if (data.warning) {
          setProviderFeedback(
            `Detected ${data.api.provider_name} · ${data.api.recorded_models.length} models recorded. Note: ${data.warning}`,
            'warning'
          );
        } else {
          setProviderFeedback(
            `Detected ${data.api.provider_name} · Recorded ${data.api.recorded_models.length} models. Key stored locally and hidden.`,
            'success'
          );
        }
      } catch (err) {
        setProviderFeedback(err.message || 'Failed to validate API key.', 'error');
      } finally {
        el.saveApiKeyBtn.disabled = false;
        el.saveApiKeyBtn.textContent = 'Save & Detect Models';
      }
    });

    el.apiModelSelect.addEventListener('change', async () => {
      const chosenModel = el.apiModelSelect.value;
      if (!chosenModel) return;
      try {
        const resp = await fetch(`${API_BASE}/api/provider/mode`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ mode: 'api', api_model: chosenModel }),
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || 'Failed to switch model.');
        applyProviderStatus(data, state.lastOllamaStatus);
        setProviderFeedback(`Active model set to ${chosenModel}.`, 'success');
      } catch (err) {
        setProviderFeedback(err.message || 'Failed to switch model.', 'error');
      }
    });

    el.refreshModelsBtn.addEventListener('click', async () => {
      setProviderFeedback('');
      el.refreshModelsBtn.disabled = true;
      try {
        const resp = await fetch(`${API_BASE}/api/provider/refresh-models`, {
          method: 'POST',
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || 'Failed to refresh models.');
        applyProviderStatus(data, state.lastOllamaStatus);
        setProviderFeedback(
          `Refreshed ${data.api.recorded_models.length} models for ${data.api.provider_name}.`,
          data.warning ? 'warning' : 'success'
        );
      } catch (err) {
        setProviderFeedback(err.message || 'Failed to refresh models.', 'error');
      } finally {
        el.refreshModelsBtn.disabled = false;
      }
    });

    el.removeApiKeyBtn.addEventListener('click', async () => {
      setProviderFeedback('');
      el.removeApiKeyBtn.disabled = true;
      try {
        const resp = await fetch(`${API_BASE}/api/provider/api-key`, {
          method: 'DELETE',
        });
        const data = await resp.json().catch(() => ({}));
        if (!resp.ok) throw new Error(data.detail || 'Failed to remove key.');
        el.apiKeyInput.value = '';
        applyProviderStatus(data, state.lastOllamaStatus);
        await fetchBackendHealth();
        setProviderFeedback('Stored API key removed. Switched back to Local Ollama.', 'success');
      } catch (err) {
        setProviderFeedback(err.message || 'Failed to remove API key.', 'error');
      } finally {
        el.removeApiKeyBtn.disabled = false;
      }
    });

    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        if (!el.settingsModal.hidden) closeSettingsModal();
        if (el.appShell.classList.contains('mobile-sidebar-open')) setMobileSidebarOpen(false);
      }
    });
  }

  function init() {
    loadPersistedState();
    applySidebarState();
    setDocumentStatus('no_document');
    renderConversations();
    renderActiveChat();
    updateSendButtonState();
    bindEvents();
    fetchBackendHealth();
    if (window.VanillaTilt) {
      window.VanillaTilt.init(document.querySelectorAll('.suggestion-card, .dropzone'), {
        max: 4,
        speed: 450,
        glare: true,
        'max-glare': 0.12,
      });
    }
  }

  init();
})();
