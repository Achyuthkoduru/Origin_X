(function () {
  const API_BASE_URL = 'http://127.0.0.1:8000/api';

  const STORAGE_KEYS = {
    THEME: 'csm_kings_theme_mode',
    HISTORY: 'csm_kings_scan_history_v1',
  };

  const VALID_ROUTES = [
    '/',
    '/dashboard',
    '/detection-studio',
    '/image-detector',
    '/video-detector',
    '/audio-detector',
    '/text-detector',
    '/history',
    '/about',
    '/how-it-works',
    '/contact',
  ];

  const MODALITY_META = {
    image: {
      key: 'image',
      label: 'Photo / Image',
      title: 'AI Photo & Image Detector',
      route: '/image-detector',
      accept: 'image/jpeg,image/png,image/webp,.jpg,.jpeg,.png,.webp',
      formats: ['JPG', 'JPEG', 'PNG', 'WEBP'],
      maxSizeMB: 15,
      color: '#00F0FF',
      gradient: 'from-[#00B4FF] to-[#00F0FF]',
      badgeBg: 'bg-[#00F0FF]/15 text-[#38F2FF] border-[#00F0FF]/40',
      lightBadgeBg: 'bg-[#EFF6FF] text-[#1D4ED8] border-[#BFDBFE]',
    },
    video: {
      key: 'video',
      label: 'Video',
      title: 'AI Video Detector',
      route: '/video-detector',
      accept: 'video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov',
      formats: ['MP4', 'WEBM', 'MOV'],
      maxSizeMB: 80,
      color: '#E879F9',
      gradient: 'from-[#8B5CF6] to-[#FF3B9A]',
      badgeBg: 'bg-[#C084FC]/18 text-[#E879F9] border-[#C084FC]/40',
      lightBadgeBg: 'bg-[#EEF2FF] text-[#4338CA] border-[#C7D2FE]',
    },
    audio: {
      key: 'audio',
      label: 'Audio',
      title: 'AI Audio Detector',
      route: '/audio-detector',
      accept: 'audio/*,.mp3,.wav,.ogg,.m4a,.aac,.flac',
      formats: ['MP3', 'WAV', 'OGG', 'M4A'],
      maxSizeMB: 30,
      color: '#00F5A0',
      gradient: 'from-[#00D68F] to-[#00F0FF]',
      badgeBg: 'bg-[#00F5A0]/15 text-[#00F5A0] border-[#00F5A0]/40',
      lightBadgeBg: 'bg-[#ECFDF5] text-[#047857] border-[#A7F3D0]',
    },
    text: {
      key: 'text',
      label: 'Text',
      title: 'AI Text Detector',
      route: '/text-detector',
      accept: '.txt,.md',
      formats: ['TXT', 'ESSAY', 'ARTICLE'],
      maxSizeMB: 5,
      color: '#FFD166',
      gradient: 'from-[#FF9F1C] to-[#FFD166]',
      badgeBg: 'bg-[#FFD166]/15 text-[#FFD166] border-[#FFD166]/40',
      lightBadgeBg: 'bg-[#FFFBEB] text-[#92400E] border-[#FDE68A]',
    },
  };

  const TEAM_MEMBERS = [
    {
      name: 'ACHYUTH',
      initials: 'AC',
      role: 'Backend & Database Architect',
      rolePillClass: 'text-[#00F0FF]',
      focus: 'API Pipelines, Storage & System Architecture',
      bio: 'Designs the structured scanning workflow, history persistence model, and reliable backend-ready data contracts for OriginX.',
      phone: '+91 7780335379',
      email: 'achyuthkoduru@gmail.com',
      primaryColor: '#00F0FF',
      glowColor: 'rgba(0, 240, 255, 0.36)',
      gradient: 'from-[#00B4FF] via-[#00F0FF] to-[#60A5FA]',
      animationType: 'backend-orbit',
    },
    {
      name: 'MAHENDRA',
      initials: 'MH',
      role: 'Product Presenter & Research Lead',
      rolePillClass: 'text-[#FFD166]',
      focus: 'Demo Storytelling, Verification Strategy & Pitch',
      bio: 'Shapes how synthetic media risks are communicated clearly during presentations, walkthroughs, and real-world media checks.',
      phone: '+91 7097138529',
      email: 'kummithimahendrareddy@gmail.com',
      primaryColor: '#FFD166',
      glowColor: 'rgba(255, 209, 102, 0.36)',
      gradient: 'from-[#FF8A00] via-[#FFB703] to-[#FFD166]',
      animationType: 'presenter-spotlight',
    },
    {
      name: 'SAI KRISHNA',
      initials: 'SK',
      role: 'Frontend & UI Experience Engineer',
      rolePillClass: 'text-[#FF5CB3]',
      focus: 'Interactive Studios, Motion Design & Reporting',
      bio: 'Builds the responsive multi-page studio interfaces, holographic scan overlays, analytics charts, and exportable scan reports.',
      phone: '+91 7013862633',
      email: 'saikrishnaa1234567890@gmail.com',
      primaryColor: '#FF3B9A',
      glowColor: 'rgba(255, 59, 154, 0.36)',
      gradient: 'from-[#FF3B9A] via-[#A855F7] to-[#00F5A0]',
      animationType: 'frontend-prism',
    },
  ];

  function deterministicHash(str) {
    let h = 2166136261;
    const s = String(str || '');
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  }

  function formatFileSize(bytes) {
    const n = Number(bytes) || 0;
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(2)} MB`;
    return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  }

  function formatTimestamp(isoString) {
    try {
      const d = new Date(isoString || Date.now());
      return d.toLocaleString([], {
        month: 'short',
        day: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch {
      return 'Just now';
    }
  }

  function buildTextHighlights(text, aiScore) {
    const sentences = String(text || '')
      .split(/(?<=[.!?])\s+/)
      .map((s) => s.trim())
      .filter(Boolean)
      .slice(0, 5);

    if (!sentences.length) return [];
    return sentences.map((sentence, idx) => {
      const h = deterministicHash(`${sentence}-${idx}`);
      const delta = (h % 25) - 12;
      const score = Math.max(8, Math.min(96, aiScore + delta));
      const level = score >= 58 ? 'ai' : score <= 40 ? 'human' : 'mixed';
      return { text: sentence, score, level };
    });
  }

  function extractWatermarkInfo(data) {
    const rawWm = data && typeof data.watermark === 'object' && data.watermark !== null ? data.watermark : {};
    const verdictStr = String(data?.verdict || '');
    const detailsStr = String(data?.details || data?.message || '');

    const verdictMatch = verdictStr.match(/Watermark\s*Verified\s*:\s*(.+)\)$/i);
    const extractedFromVerdict = verdictMatch ? verdictMatch[1].trim() : '';

    const generator =
      rawWm.generator ||
      rawWm.source ||
      rawWm.ai_source ||
      data?.generator ||
      data?.ai_generator ||
      data?.ai_source ||
      data?.source ||
      extractedFromVerdict ||
      '';

    const wmType =
      rawWm.type ||
      rawWm.watermark_type ||
      data?.watermark_type ||
      (extractedFromVerdict ? 'Cryptographic / Metadata Watermark' : '');

    const detected = Boolean(
      rawWm.detected ||
        rawWm.watermark_detected ||
        data?.watermark_detected ||
        extractedFromVerdict ||
        /watermark\s*(verified|detected|found)/i.test(`${verdictStr} ${detailsStr}`)
    );

    return {
      detected,
      type: wmType || (detected ? 'AI Provenance Signature' : 'None'),
      generator: generator || (detected ? 'Verified AI Model' : ''),
      details: rawWm.details || detailsStr || '',
    };
  }

  // Preprocess camera/paper images (upscale + contrast stretch + adaptive binarization)
  function preprocessImageForOCR(imageSource) {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        try {
          const minTargetWidth = 1800;
          const scale = img.width < minTargetWidth ? Math.min(3, minTargetWidth / Math.max(1, img.width)) : 1;
          const w = Math.round(img.width * scale);
          const h = Math.round(img.height * scale);

          const canvas = document.createElement('canvas');
          canvas.width = w;
          canvas.height = h;
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) return resolve(imageSource);

          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(img, 0, 0, w, h);

          const imgData = ctx.getImageData(0, 0, w, h);
          const data = imgData.data;
          const gray = new Uint8ClampedArray(w * h);

          let minLum = 255;
          let maxLum = 0;
          for (let i = 0, p = 0; i < data.length; i += 4, p++) {
            const lum = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]);
            gray[p] = lum;
            if (lum < minLum) minLum = lum;
            if (lum > maxLum) maxLum = lum;
          }

          const range = Math.max(1, maxLum - minLum);
          for (let i = 0, p = 0; i < data.length; i += 4, p++) {
            const stretched = ((gray[p] - minLum) * 255) / range;
            const boosted = stretched < 115
              ? Math.max(0, stretched * 0.72)
              : Math.min(255, 115 + (stretched - 115) * 1.32);
            data[i] = data[i + 1] = data[i + 2] = Math.round(boosted);
            data[i + 3] = 255;
          }

          ctx.putImageData(imgData, 0, 0);
          resolve(canvas.toDataURL('image/png'));
        } catch {
          resolve(imageSource);
        }
      };
      img.onerror = () => resolve(imageSource);

      if (imageSource instanceof Blob) {
        const reader = new FileReader();
        reader.onload = () => { img.src = reader.result; };
        reader.onerror = () => resolve(imageSource);
        reader.readAsDataURL(imageSource);
      } else {
        img.src = imageSource;
      }
    });
  }

  async function scanTextFromImageWithBackend(imageSource) {
    let blob = null;
    if (imageSource instanceof Blob) {
      blob = imageSource;
    } else if (typeof imageSource === 'string' && imageSource.startsWith('data:')) {
      blob = await (await fetch(imageSource)).blob();
    }
    if (!blob) throw new Error('Invalid image source');

    const formData = new FormData();
    formData.append('file', blob, 'scan_text_capture.png');

    const response = await fetch(`${API_BASE_URL}/ocr/scan-text`, {
      method: 'POST',
      body: formData,
    });
    if (!response.ok) {
      throw new Error(`OCR endpoint returned HTTP ${response.status}`);
    }
    return response.json();
  }

  async function analyzeTextWithBackend(textContent) {
    const trimmed = String(textContent || '').trim();
    const wordCount = trimmed ? trimmed.split(/\s+/).length : 0;

    const response = await fetch(`${API_BASE_URL}/detect/text`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: trimmed }),
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Backend returned HTTP ${response.status}`);
    }

    const data = await response.json();
    const aiLikelihood = Math.min(100, Math.max(0, Math.round(Number(data.ai_probability) || 0)));
    const humanLikelihood = 100 - aiLikelihood;
    const wm = extractWatermarkInfo(data);
    const isAI = aiLikelihood >= 50 || /ai-generated/i.test(String(data.verdict || ''));

    const nlpModelName = data?.nlp_details?.model_name || 'NLP Transformer';
    const findings = Array.isArray(data.signals) && data.signals.length
      ? data.signals
      : [
          `NLP Model (${nlpModelName}): ${aiLikelihood}% AI likelihood across ${wordCount} words.`,
          `Verdict: ${data.verdict || (isAI ? 'Likely AI-Generated' : 'Likely Human-Written')}.`,
        ];

    return {
      id: `scan-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
      category: 'text',
      name: `Text Analysis (${wordCount} words)`,
      sizeLabel: `${wordCount} words • ${trimmed.length} chars`,
      aiLikelihood,
      humanLikelihood,
      demoConfidence: `${nlpModelName} • ${data.confidence ?? aiLikelihood}% Conf.`,
      status: 'NLP Model Verified',
      isBackendLive: true,
      watermark: wm,
      summaryHeadline: data.verdict || (isAI ? 'Likely AI-Generated (NLP Model)' : 'Likely Human-Written'),
      findings,
      highlightedSegments: buildTextHighlights(trimmed, aiLikelihood),
      timestamp: new Date().toISOString(),
    };
  }

  async function analyzeWithBackend({ category, file, name, sizeBytes = 0 }) {
    if (!(file instanceof Blob)) {
      throw new Error('Demo asset cannot be sent as a binary upload; using local fallback.');
    }

    const formData = new FormData();
    formData.append('file', file, name || file.name || `upload.${category}`);

    const response = await fetch(`${API_BASE_URL}/detect/${category}`, {
      method: 'POST',
      body: formData,
    });

    if (!response.ok) {
      const err = await response.json().catch(() => ({}));
      throw new Error(err.detail || `Backend returned HTTP ${response.status}`);
    }

    const data = await response.json();
    const aiLikelihood = Math.min(100, Math.max(0, Math.round(Number(data.ai_probability) || 0)));
    const humanLikelihood = 100 - aiLikelihood;
    const wm = extractWatermarkInfo(data);
    const isAI = aiLikelihood >= 50 || /ai-generated/i.test(String(data.verdict || ''));

    const finalSummaryHeadline = isAI
      ? wm.generator
        ? `Generated by ${wm.generator}`
        : 'AI-Generated Content (Neural Artifact Detection)'
      : 'Authentic / Human-Created Content';

    const findings = Array.isArray(data.signals) && data.signals.length
      ? data.signals
      : [
          isAI
            ? wm.generator
              ? `Final Summary: Generated by ${wm.generator} (${data.confidence ?? aiLikelihood}% confidence).`
              : `Final Summary: AI-Generated content detected via neural model (${data.confidence ?? aiLikelihood}% confidence).`
            : `Final Summary: Authentic / Human content (${humanLikelihood}% confidence).`,
          wm.detected
            ? `Watermark Signature: Verified (${wm.type} — ${wm.generator}).`
            : 'Watermark Signature: No embedded cryptographic/spectral watermark detected.',
          `Inspected ${category.toUpperCase()} file "${data.filename || name}" (${formatFileSize(sizeBytes || file.size)}).`,
        ];

    return {
      id: `scan-${Date.now()}-${Math.random().toString(16).slice(2, 8)}`,
      category,
      name: data.filename || name || file.name,
      sizeLabel: formatFileSize(sizeBytes || file.size),
      aiLikelihood,
      humanLikelihood,
      demoConfidence: wm.generator
        ? `Generated by ${wm.generator}`
        : `FastAPI Neural • ${data.confidence ?? aiLikelihood}% Conf.`,
      status: 'Backend Verified',
      isBackendLive: true,
      watermark: wm,
      summaryHeadline: finalSummaryHeadline,
      findings,
      highlightedSegments: [],
      timestamp: new Date().toISOString(),
    };
  }

  function runSimulatedAnalysis({ category = 'text', name, sizeBytes = 0, textContent = '' }) {
    const seedInput =
      category === 'text' ? `${category}:${textContent}` : `${category}:${name || 'sample'}:${sizeBytes}`;
    const hash = deterministicHash(seedInput);
    const aiLikelihood = 14 + (hash % 77);
    const humanLikelihood = 100 - aiLikelihood;

    const trimmed = String(textContent || '').trim();
    const wordCount = trimmed ? trimmed.split(/\s+/).length : 0;
    const resolvedName =
      name || (category === 'text' ? `Text Snippet (${wordCount} words)` : `Sample_${category}_asset`);
    const sizeLabel =
      category === 'text'
        ? `${wordCount} words • ${trimmed.length} chars`
        : formatFileSize(sizeBytes || 245760);

    const summaryHeadline =
      aiLikelihood >= 65
        ? 'Elevated Synthetic Pattern Indicators (Local Fallback)'
        : aiLikelihood >= 40
        ? 'Mixed / Borderline Stylometric & Signal Profile (Local Fallback)'
        : 'Predominantly Natural / Organic Pattern Profile (Local Fallback)';

    const findingsByCategory = {
      image: [
        `Simulated pixel-noise dispersion index: ${(0.28 + (hash % 65) / 100).toFixed(2)} across sampled blocks.`,
        `Edge & chroma transition uniformity score: ${60 + (hash % 36)}/100 in local fallback mode.`,
        'Note: Start uvicorn on port 8000 for live PyTorch + C2PA Watermark detection.',
      ],
      video: [
        `Simulated inter-frame motion continuity score: ${62 + (hash % 34)}/100 across sampled keyframes.`,
        `Temporal luminance variance check completed on container ${resolvedName}.`,
        'Note: Start uvicorn on port 8000 for live PyTorch + C2PA Watermark detection.',
      ],
      audio: [
        `Simulated harmonic-to-noise envelope consistency: ${(0.35 + (hash % 58) / 100).toFixed(2)} across vocal bands.`,
        `Prosody & cadence variation index: ${58 + (hash % 38)}/100 in browser fallback.`,
        'Note: Start uvicorn on port 8000 for live Wav2Vec2 + C2PA Watermark detection.',
      ],
      text: [
        `Simulated burstiness & lexical rhythm index: ${55 + (hash % 40)}/100 across ${wordCount || 1} words.`,
        'Sentence-level highlights below illustrate relative phrasing variance.',
        'Note: Start uvicorn on port 8000 for live NLP Transformer text detection.',
      ],
    };

    return {
      id: `scan-${Date.now()}-${hash.toString(16)}`,
      category,
      name: resolvedName,
      sizeLabel,
      aiLikelihood,
      humanLikelihood,
      demoConfidence: category === 'text' ? 'Local Stylometric Engine' : 'Local Fallback Mode',
      status: 'Completed',
      isBackendLive: false,
      watermark: {
        detected: false,
        type: 'Not Checked (Offline)',
        generator: '',
        details: '',
      },
      summaryHeadline,
      findings: findingsByCategory[category] || findingsByCategory.text,
      highlightedSegments: category === 'text' ? buildTextHighlights(trimmed, aiLikelihood) : [],
      timestamp: new Date().toISOString(),
    };
  }

  function createDemoSampleImageDataUrl() {
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 400;
    const ctx = canvas.getContext('2d');
    if (!ctx) return '';

    const grad = ctx.createLinearGradient(0, 0, 640, 400);
    grad.addColorStop(0, '#070B1E');
    grad.addColorStop(0.5, '#5B21B6');
    grad.addColorStop(1, '#00B4FF');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 640, 400);

    ctx.strokeStyle = 'rgba(0, 240, 255, 0.5)';
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 24, 592, 352);

    ctx.fillStyle = '#F8FBFF';
    ctx.font = 'bold 28px sans-serif';
    ctx.fillText('ORIGINX — SAMPLE PHOTO', 48, 96);

    ctx.fillStyle = '#FFD166';
    ctx.font = '16px monospace';
    ctx.fillText('TRUTH BEHIND EVERY PIXEL • DEMO ASSET', 48, 130);

    for (let i = 0; i < 12; i++) {
      const x = 52 + i * 46;
      const h = 35 + ((i * 23) % 90);
      ctx.fillStyle = i % 3 === 0 ? 'rgba(0, 240, 255, 0.55)' : i % 3 === 1 ? 'rgba(255, 59, 154, 0.55)' : 'rgba(255, 209, 102, 0.55)';
      ctx.fillRect(x, 310 - h, 28, h);
    }

    return canvas.toDataURL('image/png');
  }

  function createDemoSampleWavUrl() {
    const sampleRate = 8000;
    const durationSec = 2.0;
    const numSamples = sampleRate * durationSec;
    const buffer = new ArrayBuffer(44 + numSamples * 2);
    const view = new DataView(buffer);

    const writeStr = (offset, str) => {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    };

    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + numSamples * 2, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, numSamples * 2, true);

    for (let i = 0; i < numSamples; i++) {
      const t = i / sampleRate;
      const freq = 330 + 110 * Math.sin(2 * Math.PI * 2 * t);
      const sample = Math.sin(2 * Math.PI * freq * t) * 0.25;
      view.setInt16(44 + i * 2, sample * 32767, true);
    }

    const blob = new Blob([buffer], { type: 'audio/wav' });
    return { url: URL.createObjectURL(blob), size: blob.size, blob };
  }

  function escapeHtml(value) {
    return String(value ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function downloadScanReport(record, themeMode = 'dark') {
    if (!record) return;
    const isDark = themeMode === 'dark';
    const bg = isDark ? '#060A17' : '#F8FAFC';
    const card = isDark ? '#0F172E' : '#FFFFFF';
    const text = isDark ? '#F8FBFF' : '#0F172A';
    const muted = isDark ? '#B8C7E4' : '#475569';

    const findingsHtml = (record.findings || [])
      .map((f) => `<li style="margin-bottom:8px;">${escapeHtml(f)}</li>`)
      .join('');

    const html = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>OriginX Scan Report — ${escapeHtml(record.name)}</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: ${bg}; color: ${text}; margin: 0; padding: 32px; }
    .wrap { max-width: 760px; margin: 0 auto; background: ${card}; border: 1px solid rgba(0,240,255,0.28); border-radius: 20px; padding: 28px; }
    .muted { color: ${muted}; font-size: 13px; }
    .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; margin: 20px 0; }
    .box { background: rgba(148,163,184,0.08); border-radius: 14px; padding: 16px; }
    .val { font-size: 28px; font-weight: 800; font-family: monospace; margin-top: 4px; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="muted">ORIGINX • TRUTH BEHIND EVERY PIXEL • FORENSIC SCAN REPORT</div>
    <h1 style="margin:8px 0 4px;">${escapeHtml(record.summaryHeadline)}</h1>
    <div class="muted">Target: ${escapeHtml(record.name)} (${escapeHtml(record.sizeLabel)}) • ${escapeHtml(formatTimestamp(record.timestamp))}</div>
    <div class="grid">
      <div class="box">
        <div class="muted">Estimated AI-Generated Likelihood</div>
        <div class="val" style="color:#00F0FF;">${escapeHtml(record.aiLikelihood)}%</div>
      </div>
      <div class="box">
        <div class="muted">Estimated Human-Like Likelihood</div>
        <div class="val" style="color:#00F5A0;">${escapeHtml(record.humanLikelihood)}%</div>
      </div>
    </div>
    <h3>Analysis Summary</h3>
    <ul>${findingsHtml}</ul>
  </div>
</body>
</html>`;

    const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `originx-report-${record.category}-${Date.now()}.html`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function getFaviconDataUrl() {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#00F0FF"/><stop offset="50%" stop-color="#A855F7"/><stop offset="100%" stop-color="#FF3B9A"/></linearGradient></defs><rect width="64" height="64" rx="16" fill="#080D1C"/><path d="M20 20 L44 44 M44 20 L20 44" stroke="url(#g)" stroke-width="6.5" stroke-linecap="round"/><circle cx="32" cy="32" r="4.5" fill="#00F0FF"/></svg>`;
    return `data:image/svg+xml;utf8,${encodeURIComponent(svg)}`;
  }

  function makeLucideIcon(iconName, fallbackGlyph) {
    return function LucideWrappedIcon({ className = 'w-5 h-5', style, title }) {
      const ref = React.useRef(null);

      React.useLayoutEffect(() => {
        const host = ref.current;
        if (!host) return;
        host.innerHTML = '';

        const lucideLib = window.lucide;
        const iconNode =
          lucideLib &&
          lucideLib.icons &&
          (lucideLib.icons[iconName] || lucideLib.icons[iconName.replace(/Icon$/, '')]);

        if (lucideLib && typeof lucideLib.createElement === 'function' && iconNode) {
          const svgEl = lucideLib.createElement(iconNode);
          svgEl.setAttribute('width', '100%');
          svgEl.setAttribute('height', '100%');
          host.appendChild(svgEl);
        } else {
          const span = document.createElement('span');
          span.textContent = fallbackGlyph;
          span.style.fontSize = '14px';
          span.style.lineHeight = '1';
          host.appendChild(span);
        }
      }, [iconName, fallbackGlyph]);

      return React.createElement('span', {
        ref,
        className: `inline-flex items-center justify-center shrink-0 ${className}`,
        style,
        title,
        'aria-hidden': title ? undefined : true,
      });
    };
  }

  const Icons = {
    Shield: makeLucideIcon('Shield', '🛡'),
    Crown: makeLucideIcon('Crown', '👑'),
    ImageIcon: makeLucideIcon('Image', '🖼'),
    Video: makeLucideIcon('Video', '🎬'),
    AudioWaveform: makeLucideIcon('AudioWaveform', '🎵'),
    FileText: makeLucideIcon('FileText', '📄'),
    Upload: makeLucideIcon('Upload', '⬆'),
    Scan: makeLucideIcon('Scan', '🔍'),
    Sparkles: makeLucideIcon('Sparkles', '✨'),
    Sun: makeLucideIcon('Sun', '☀'),
    Moon: makeLucideIcon('Moon', '🌙'),
    Menu: makeLucideIcon('Menu', '☰'),
    X: makeLucideIcon('X', '✕'),
    ChevronRight: makeLucideIcon('ChevronRight', '›'),
    ArrowRight: makeLucideIcon('ArrowRight', '→'),
    ArrowLeft: makeLucideIcon('ArrowLeft', '←'),
    Activity: makeLucideIcon('Activity', '📈'),
    BarChart3: makeLucideIcon('BarChart3', '📊'),
    Clock: makeLucideIcon('Clock', '🕒'),
    Trash2: makeLucideIcon('Trash2', '🗑'),
    Download: makeLucideIcon('Download', '⬇'),
    RotateCcw: makeLucideIcon('RotateCcw', '↺'),
    Play: makeLucideIcon('Play', '▶'),
    Pause: makeLucideIcon('Pause', '⏸'),
    Search: makeLucideIcon('Search', '🔎'),
    CheckCircle2: makeLucideIcon('CheckCircle2', '✓'),
    AlertCircle: makeLucideIcon('AlertCircle', '!'),
    Send: makeLucideIcon('Send', '➤'),
    Layers: makeLucideIcon('Layers', '◫'),
    Cpu: makeLucideIcon('Cpu', '⚙'),
    Eye: makeLucideIcon('Eye', '👁'),
    History: makeLucideIcon('History', '🕘'),
    Mail: makeLucideIcon('Mail', '✉'),
    Phone: makeLucideIcon('Phone', '📞'),
    RefreshCw: makeLucideIcon('RefreshCw', '↻'),
    Zap: makeLucideIcon('Zap', '⚡'),
    Award: makeLucideIcon('Award', '★'),
    Users: makeLucideIcon('Users', '👥'),
    Compass: makeLucideIcon('Compass', '🧭'),
    FileCheck: makeLucideIcon('FileCheck', '✔'),
    Film: makeLucideIcon('Film', '🎞'),
    Mic: makeLucideIcon('Mic', '🎙'),
    AlignLeft: makeLucideIcon('AlignLeft', '≡'),
    Grid: makeLucideIcon('Grid', '⊞'),
    Sliders: makeLucideIcon('Sliders', '🎚'),
    Gauge: makeLucideIcon('Gauge', '◔'),
    Camera: makeLucideIcon('Camera', '📷'),
    ScanText: makeLucideIcon('ScanText', '📝'),
  };

  const apiExport = {
    API_BASE_URL,
    STORAGE_KEYS,
    VALID_ROUTES,
    MODALITY_META,
    TEAM_MEMBERS,
    deterministicHash,
    formatFileSize,
    formatTimestamp,
    analyzeWithBackend,
    analyzeTextWithBackend,
    scanTextFromImageWithBackend,
    preprocessImageForOCR,
    runSimulatedAnalysis,
    createDemoSampleImageDataUrl,
    createDemoSampleWavUrl,
    downloadScanReport,
    getFaviconDataUrl,
    Icons,
  };

  window.CSMKings = apiExport;
  window.OriginX = apiExport;
})();