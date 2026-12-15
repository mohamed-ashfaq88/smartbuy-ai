import express from 'express';
import dotenv from 'dotenv';
import path from 'path';
import zlib from 'zlib';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';

dotenv.config();

const app = express();
app.use(express.json({ limit: '15mb' }));

const __dirname = path.dirname(fileURLToPath(import.meta.url));
app.use(express.static(path.join(__dirname, 'public')));

// --- Lazy App Icon Generator (192x192 & 512x512 PNG for Android/iOS) ---
let crcTable = null;
function getCrcTable() {
  if (crcTable) return crcTable;
  crcTable = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    crcTable[n] = c;
  }
  return crcTable;
}

function crc32(buf) {
  const table = getCrcTable();
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = table[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function generateAppIconPng(size) {
  const rowSize = 1 + size * 3;
  const raw = Buffer.alloc(size * rowSize);

  for (let y = 0; y < size; y++) {
    const rowOffset = y * rowSize;
    raw[rowOffset] = 0;
    const ny = y / size;

    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const t = (nx + ny) / 2;

      let r = Math.round(109 + (192 - 109) * t);
      let g = Math.round(40 + (38 - 40) * t);
      let b = Math.round(217 + (211 - 217) * t);

      const inBagBody = nx >= 0.30 && nx <= 0.70 && ny >= 0.38 && ny <= 0.74;
      const dx = nx - 0.50;
      const dy = ny - 0.38;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const inHandle = ny < 0.38 && dist >= 0.09 && dist <= 0.145;

      if (inBagBody || inHandle) {
        r = 255;
        g = 255;
        b = 255;
      }

      const px = rowOffset + 1 + x * 3;
      raw[px] = r;
      raw[px + 1] = g;
      raw[px + 2] = b;
    }
  }

  const signature = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;

  const compressed = zlib.deflateSync(raw);
  return Buffer.concat([
    signature,
    makePngChunk('IHDR', ihdr),
    makePngChunk('IDAT', compressed),
    makePngChunk('IEND', Buffer.alloc(0)),
  ]);
}

let icon192 = null;
let icon512 = null;

app.get('/icon-192.png', (req, res) => {
  if (!icon192) icon192 = generateAppIconPng(192);
  res.setHeader('Content-Type', 'image/png');
  res.setHeader('Cache-Control', 'public, max-age=86400');
  res.send(icon192);
});

app.get('/icon-512.png', (req, res) => {
  if (!icon512) icon512 = generateAppIconPng(512);
  res.setHeader('Content-Type', 'image/png');
  res.setHeader('Cache-Control', 'public, max-age=86400');
  res.send(icon512);
});

app.get('/health', (req, res) => {
  res.status(200).send('ok');
});

app.get('/.well-known/assetlinks.json', (req, res) => {
  res.setHeader('Content-Type', 'application/json');
  res.send(process.env.ASSETLINKS_JSON || '[]');
});

// --- Fast SmartBuy AI Engine ---
const MODEL_FALLBACK_CHAIN = [
  process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite',
  'gemini-3.6-flash',
  'gemini-4-hydrogen',
  'gemini-3.8-flash',
].filter((model, index, arr) => model && arr.indexOf(model) === index);

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const sessions = new Map();
const MAX_SESSIONS = 200;

// In-memory speed caches
const scanCache = new Map();
const SCAN_CACHE_TTL_MS = 10 * 60 * 1000;

const mcqCache = new Map();
const MCQ_CACHE_TTL_MS = 60 * 60 * 1000;

const SYSTEM_INSTRUCTION = `
You are SmartBuy, a fast, expert Personal Shopping Assistant for Indian shopping websites (Amazon.in, Flipkart, Myntra, Ajio, Croma, Reliance Digital, Tata CLiQ, Nykaa, Vijay Sales, Decathlon).

Keep every reply crisp, scannable, and concise—never write long walls of text.
NOTE: The UI has already greeted the user. Jump straight into helping.

MULTIMODAL INPUTS (PHOTOS, PDFs & VOICE AUDIO):
- Photo: Identify item type, brand, color, style, or visible model/SKU code. If an exact product/code is visible, call \`scan_shopping_websites\` immediately; otherwise call \`ask_mcq_questions\` to confirm budget and size.
- PDF: Extract key specs/requirements. If specs & budget are clear, scan websites immediately; otherwise ask 3–4 quick MCQs.
- Voice audio: Listen and respond directly.

WORKFLOW:
1. ASK 5 TO 6 PRODUCT-SPECIFIC MCQs FIRST (USE \`ask_mcq_questions\`):
   - Whenever the user asks for ANY product without full specs, ALWAYS call \`ask_mcq_questions\`—do NOT write plain numbered questions in text and do NOT scan websites yet.
   - Generate 5 to 6 tailored multiple-choice questions for THAT product with 4 to 5 concise options and a brief 1-line \`hint\`.
   - EXCEPTIONS (Call \`scan_shopping_websites\` directly):
     a) Exact clothing code, SKU, or full model number (e.g., "Zara 4387/240", "Nike CW2288-111").
     b) User just submitted MCQ answers or full specs + budget.

2. SCAN LIVE WEBSITES:
   - Call \`scan_shopping_websites\` with 1 focused Indian shopping query matching their requirements.

3. PRESENT RANKED PERFECT MATCHES:
   - Highlight **#1 Perfect Match** and **Lowest Price Pick**.
   - Include a compact Markdown table:
     | Product | Website | Price (₹) | Why It Matches | Link |
   - ONLY use real URLs from \`scan_shopping_websites\`. Never invent links.
   - End with clickable next-step buttons on the last line:
     [OPTIONS: Narrow down further with more MCQs | Compare top 2 side-by-side | Show cheaper options | Search another product]
`;

const askMcqTool = {
  name: 'ask_mcq_questions',
  description:
    'Displays 5 to 6 interactive multiple-choice questions (MCQs) tailored to the product so the customer can tap their requirements before scanning websites.',
  parameters: {
    type: Type.OBJECT,
    properties: {
      intro: {
        type: Type.STRING,
        description: 'Crisp 1-sentence intro.',
      },
      questions: {
        type: Type.ARRAY,
        description: '5 to 6 product-specific multiple-choice questions.',
        items: {
          type: Type.OBJECT,
          properties: {
            id: { type: Type.STRING },
            question: { type: Type.STRING },
            hint: { type: Type.STRING },
            allowMultiple: { type: Type.BOOLEAN },
            options: {
              type: Type.ARRAY,
              items: { type: Type.STRING },
            },
          },
          required: ['id', 'question', 'allowMultiple', 'options'],
        },
      },
    },
    required: ['intro', 'questions'],
  },
};

const scanShoppingTool = {
  name: 'scan_shopping_websites',
  description:
    'Scans major Indian shopping websites in real time to return current prices, store names, images, and direct product links.',
  parameters: {
    type: Type.OBJECT,
    properties: {
      searchQuery: {
        type: Type.STRING,
        description: 'One focused Indian shopping query.',
      },
    },
    required: ['searchQuery'],
  },
};

function isRetryableError(err) {
  const status = err?.status || err?.code;
  const msg = String(err?.message || '').toLowerCase();
  return (
    status === 503 ||
    status === 429 ||
    status === 500 ||
    msg.includes('503') ||
    msg.includes('429') ||
    msg.includes('high demand') ||
    msg.includes('spike') ||
    msg.includes('overloaded') ||
    msg.includes('unavailable') ||
    msg.includes('resource_exhausted')
  );
}

function buildConfigForModel(model, baseConfig, allowMinimal = false) {
  const config = { ...baseConfig };
  const supportsMinimal =
    model.includes('3.5-flash-lite') ||
    model.includes('3.6-flash') ||
    model.includes('3.1-flash-lite');

  if (!model.startsWith('gemini-2.5')) {
    config.thinkingConfig = {
      thinkingLevel: allowMinimal && supportsMinimal ? 'MINIMAL' : 'LOW',
    };
  }
  return config;
}

async function generateWithFallback(contents, baseConfig, preferredModel = null, allowMinimal = false) {
  const modelsToTry = preferredModel
    ? [preferredModel, ...MODEL_FALLBACK_CHAIN.filter((m) => m !== preferredModel)]
    : MODEL_FALLBACK_CHAIN;

  let lastError = null;

  for (let i = 0; i < modelsToTry.length; i++) {
    const model = modelsToTry[i];
    try {
      const response = await ai.models.generateContent({
        model,
        contents,
        config: buildConfigForModel(model, baseConfig, allowMinimal),
      });
      return { response, modelUsed: model };
    } catch (err) {
      lastError = err;
      console.warn(`[SmartBuy Failover] ${model} failed: ${err.message}`);
      if (!isRetryableError(err) && i === modelsToTry.length - 1) {
        throw err;
      }
      // Immediate failover with zero artificial sleep
    }
  }

  throw lastError;
}

async function scanShoppingWebsites(searchQuery) {
  const cacheKey = searchQuery.trim().toLowerCase();
  const cached = scanCache.get(cacheKey);
  if (cached && Date.now() - cached.time < SCAN_CACHE_TTL_MS) {
    return cached.data;
  }

  if (process.env.SERPER_API_KEY && process.env.SERPER_API_KEY !== 'your_serper_api_key_here') {
    const response = await fetch('https://google.serper.dev/shopping', {
      method: 'POST',
      headers: {
        'X-API-KEY': process.env.SERPER_API_KEY,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        q: searchQuery,
        gl: 'in',
        hl: 'en',
        num: 8,
      }),
      signal: AbortSignal.timeout(7000),
    });

    const data = await response.json();
    const items = (data.shopping || []).slice(0, 8).map((item) => ({
      title: item.title,
      price: item.price || 'Check site',
      source: item.source || 'Online Store',
      link: item.link,
      rating: item.rating ? `${item.rating} ★` : 'N/A',
      imageUrl: item.imageUrl || '',
    }));

    const result = { provider: 'serper_shopping', items };
    if (scanCache.size > 150) scanCache.delete(scanCache.keys().next().value);
    scanCache.set(cacheKey, { time: Date.now(), data: result });
    return result;
  }

  try {
    const { response: searchRes } = await generateWithFallback(
      `Find 5 real Indian shopping listings (Amazon.in, Flipkart, Croma, Reliance Digital, Myntra, Ajio) for: "${searchQuery}". Return title, store, INR price, key specs, and URL.`,
      { tools: [{ googleSearch: {} }] },
      null,
      true
    );

    const chunks = searchRes.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
    const verifiedLinks = chunks
      .filter((c) => c.web?.uri)
      .slice(0, 8)
      .map((c) => ({ title: c.web.title, link: c.web.uri }));

    const result = {
      provider: 'gemini_google_search',
      rawSummary: searchRes.text,
      verifiedLinks,
      items: [],
    };
    scanCache.set(cacheKey, { time: Date.now(), data: result });
    return result;
  } catch (err) {
    return {
      provider: 'scan_unavailable',
      error:
        'Live website scan needs a free SERPER_API_KEY in Render Environment Variables for fast shopping results.',
      items: [],
    };
  }
}

function normalizeProductCacheKey(text) {
  return text
    .toLowerCase()
    .replace(/^(i want to buy|i am looking for|looking for|buy|need|search for|find me|a|an|the)\s+/gi, '')
    .replace(/[^a-z0-9\s]/g, '')
    .trim();
}

app.post('/api/chat', async (req, res) => {
  const wantsStream = (req.headers.accept || '').includes('application/x-ndjson');

  const sendEvent = (payload) => {
    if (wantsStream && !res.writableEnded) {
      res.write(JSON.stringify(payload) + '\n');
    }
  };

  const finishResponse = (statusCode, payload) => {
    if (wantsStream) {
      if (!res.writableEnded) {
        res.write(JSON.stringify({ type: 'done', ...payload }) + '\n');
        res.end();
      }
    } else {
      res.status(statusCode).json(payload);
    }
  };

  if (wantsStream) {
    res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    if (typeof res.flushHeaders === 'function') res.flushHeaders();
  }

  try {
    if (!process.env.GEMINI_API_KEY) {
      return finishResponse(500, {
        error: 'GEMINI_API_KEY is missing. Add it under Environment Variables in Render.',
      });
    }

    const { sessionId, message, attachments } = req.body;
    const cleanText = (message || '').trim();
    const validAttachments = Array.isArray(attachments)
      ? attachments.filter((a) => a && a.mimeType && a.data).slice(0, 3)
      : [];

    if (!sessionId || (!cleanText && validAttachments.length === 0)) {
      return finishResponse(400, {
        error: 'Please enter a message, record voice, or attach a file.',
      });
    }

    if (!sessions.has(sessionId)) {
      if (sessions.size >= MAX_SESSIONS) {
        sessions.delete(sessions.keys().next().value);
      }
      sessions.set(sessionId, []);
    }

    let history = sessions.get(sessionId);
    if (history.length > 12) {
      history = history.slice(-10);
      sessions.set(sessionId, history);
    }

    // --- FAST PATH 1: Instant MCQ Cache for Short Product Queries ---
    const isShortProductQuery =
      validAttachments.length === 0 &&
      cleanText.length > 0 &&
      cleanText.length <= 45 &&
      !cleanText.includes('My preferences:') &&
      !/\d{4,}/.test(cleanText);

    if (isShortProductQuery) {
      const mcqKey = normalizeProductCacheKey(cleanText);
      const cachedMcq = mcqCache.get(mcqKey);
      if (cachedMcq && Date.now() - cachedMcq.time < MCQ_CACHE_TTL_MS) {
        history.push({ role: 'user', parts: [{ text: cleanText }] });
        history.push({ role: 'model', parts: [{ text: cachedMcq.historySummary }] });
        return finishResponse(200, {
          reply: cachedMcq.intro,
          mcqQuestions: cachedMcq.questions,
          suggestedOptions: [],
          products: [],
          searchQueryUsed: null,
        });
      }
    }

    // --- FAST PATH 2: Direct Search Query + Immediate Product Card Streaming on MCQ Submit ---
    const isMcqSubmission =
      validAttachments.length === 0 && cleanText.includes('My preferences:');

    if (isMcqSubmission) {
      sendEvent({ type: 'status', text: 'Building search query from your MCQ picks...' });

      const recentContext = history
        .slice(-4)
        .map((m) => `${m.role}: ${m.parts?.[0]?.text || ''}`)
        .join('\n');

      // Ultra-fast single-turn MINIMAL thinking query builder (~300ms)
      const { response: queryRes, modelUsed } = await generateWithFallback(
        `Context:\n${recentContext}\n\nCustomer MCQ submission:\n${cleanText}\n\nOutput ONLY one concise Indian shopping search query (max 10 words, e.g., "gaming laptop RTX 4050 16GB under 75000 India") with no quotes or extra text.`,
        { maxOutputTokens: 60 },
        null,
        true
      );

      const searchQuery =
        (queryRes.text || '').replace(/["\n]/g, ' ').trim() ||
        cleanText.replace(/My preferences:/gi, '').slice(0, 80);

      sendEvent({ type: 'status', text: `Scanning Indian stores for "${searchQuery}"...` });

      const scanData = await scanShoppingWebsites(searchQuery);
      const scannedProducts = scanData.items || [];

      // Stream product cards to the screen IMMEDIATELY before generating the comparison table
      if (scannedProducts.length > 0) {
        sendEvent({
          type: 'products',
          products: scannedProducts,
          searchQueryUsed: searchQuery,
        });
      }

      sendEvent({ type: 'status', text: 'Ranking #1 Perfect Match & comparison table...' });

      const summaryPrompt = `Customer context:\n${recentContext}\n\n${cleanText}\n\nLIVE SCAN RESULTS:\n${JSON.stringify(
        scanData
      )}\n\nPresent the top matches concisely, highlight **#1 Perfect Match** and **Lowest Price Pick**, include the compact Markdown table using ONLY real URLs above, and end with [OPTIONS: ...].`;

      const { response: finalRes } = await generateWithFallback(
        summaryPrompt,
        {
          systemInstruction: SYSTEM_INSTRUCTION,
          maxOutputTokens: 1100,
        },
        modelUsed,
        true
      );

      const rawText = finalRes.text || 'Here are the best matches found for your preferences.';
      history.push({ role: 'user', parts: [{ text: cleanText }] });
      history.push({ role: 'model', parts: [{ text: rawText }] });

      let replyText = rawText;
      let suggestedOptions = [];
      const optionsMatch = replyText.match(/\[OPTIONS:\s*([\s\S]*?)\]/i);
      if (optionsMatch) {
        suggestedOptions = optionsMatch[1]
          .split('|')
          .map((opt) => opt.trim())
          .filter(Boolean)
          .slice(0, 6);
        replyText = replyText.replace(/\[OPTIONS:\s*[\s\S]*?\]/i, '').trim();
      }

      return finishResponse(200, {
        reply: replyText,
        mcqQuestions: [],
        suggestedOptions,
        products: scannedProducts,
        searchQueryUsed: searchQuery,
      });
    }

    // --- GENERAL PATH: Photos, PDFs, Voice Audio, SKU Codes, or Custom Requests ---
    if (validAttachments.length > 0) {
      sendEvent({ type: 'status', text: 'Analyzing your attached photo / PDF / audio...' });
    } else {
      sendEvent({ type: 'status', text: 'Preparing product questions...' });
    }

    const defaultPrompt = validAttachments.some((a) => a.mimeType.startsWith('audio/'))
      ? 'Listen to this voice message and help me find the exact product I need.'
      : 'Analyze the attached file(s) and help me find or compare matching products on Indian shopping websites.';

    const effectivePrompt = cleanText || defaultPrompt;
    const currentUserParts = [{ text: effectivePrompt }];

    for (const att of validAttachments) {
      currentUserParts.push({
        inlineData: {
          mimeType: att.mimeType,
          data: att.data,
        },
      });
    }

    const attachmentNote =
      validAttachments.length > 0
        ? ` [Attached: ${validAttachments.map((a) => a.name || a.mimeType).join(', ')}]`
        : '';

    const turnContents = [...history, { role: 'user', parts: currentUserParts }];

    let { response, modelUsed } = await generateWithFallback(
      turnContents,
      {
        systemInstruction: SYSTEM_INSTRUCTION,
        tools: [{ functionDeclarations: [askMcqTool, scanShoppingTool] }],
        maxOutputTokens: 1400,
      },
      null,
      turnContents.length === 1
    );

    // Subcase A: Model returned structured MCQs
    const mcqCall = response.functionCalls?.find((c) => c.name === 'ask_mcq_questions');
    if (mcqCall && Array.isArray(mcqCall.args?.questions) && mcqCall.args.questions.length > 0) {
      const intro =
        mcqCall.args.intro ||
        'Answer these quick multiple-choice questions so I can find your exact match:';
      const questions = mcqCall.args.questions.slice(0, 6);

      const historySummary =
        `${intro}\n` +
        questions.map((q, i) => `Q${i + 1}: ${q.question} (${(q.options || []).join(' / ')})`).join('\n');

      if (isShortProductQuery) {
        const mcqKey = normalizeProductCacheKey(cleanText);
        if (mcqCache.size > 100) mcqCache.delete(mcqCache.keys().next().value);
        mcqCache.set(mcqKey, {
          time: Date.now(),
          intro,
          questions,
          historySummary,
        });
      }

      history.push({ role: 'user', parts: [{ text: effectivePrompt + attachmentNote }] });
      history.push({ role: 'model', parts: [{ text: historySummary }] });

      return finishResponse(200, {
        reply: intro,
        mcqQuestions: questions,
        suggestedOptions: [],
        products: [],
        searchQueryUsed: null,
      });
    }

    // Subcase B: Model requested a live website scan
    let scannedProducts = [];
    let searchQueriesUsed = [];

    const scanCalls = (response.functionCalls || [])
      .filter((call) => call.name === 'scan_shopping_websites')
      .slice(0, 2);

    if (scanCalls.length > 0) {
      sendEvent({
        type: 'status',
        text: `Scanning live Indian stores for "${scanCalls[0].args.searchQuery}"...`,
      });

      const scanResults = await Promise.all(
        scanCalls.map(async (call) => {
          const query = call.args.searchQuery;
          searchQueriesUsed.push(query);
          const scanData = await scanShoppingWebsites(query);
          if (scanData.items && scanData.items.length > 0) {
            scannedProducts.push(...scanData.items);
          }
          return { query, scanData };
        })
      );

      if (scannedProducts.length > 0) {
        sendEvent({
          type: 'products',
          products: scannedProducts,
          searchQueryUsed: searchQueriesUsed.join(' • '),
        });
      }

      sendEvent({ type: 'status', text: 'Comparing prices & top picks...' });

      const scanSummaryPrompt = `User request: ${effectivePrompt + attachmentNote}\n\nLIVE SCAN RESULTS:\n${JSON.stringify(
        scanResults
      )}\n\nPresent the top matches concisely with **#1 Perfect Match**, **Lowest Price Pick**, a compact Markdown table using ONLY real URLs above, and [OPTIONS: ...].`;

      const secondTurn = await generateWithFallback(
        scanSummaryPrompt,
        {
          systemInstruction: SYSTEM_INSTRUCTION,
          maxOutputTokens: 1100,
        },
        modelUsed,
        true
      );
      response = secondTurn.response;
    }

    const rawText = response.text || 'I could not generate a response. Please try again.';

    history.push({ role: 'user', parts: [{ text: effectivePrompt + attachmentNote }] });
    history.push({ role: 'model', parts: [{ text: rawText }] });

    let replyText = rawText;
    let suggestedOptions = [];

    const optionsMatch = replyText.match(/\[OPTIONS:\s*([\s\S]*?)\]/i);
    if (optionsMatch) {
      suggestedOptions = optionsMatch[1]
        .split('|')
        .map((opt) => opt.trim())
        .filter(Boolean)
        .slice(0, 6);
      replyText = replyText.replace(/\[OPTIONS:\s*[\s\S]*?\]/i, '').trim();
    }

    return finishResponse(200, {
      reply: replyText,
      mcqQuestions: [],
      suggestedOptions,
      products: scannedProducts,
      searchQueryUsed: searchQueriesUsed.length > 0 ? searchQueriesUsed.join(' • ') : null,
    });
  } catch (error) {
    console.error('Chat Error:', error);
    if (isRetryableError(error)) {
      return finishResponse(503, {
        error: 'Google AI servers are temporarily busy right now. Wait 10 seconds and tap Send again.',
      });
    }
    return finishResponse(500, {
      error: error.message || 'Server error while processing request.',
    });
  }
});

app.post('/api/reset', (req, res) => {
  const { sessionId } = req.body;
  if (sessionId) sessions.delete(sessionId);
  res.json({ ok: true });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`SmartBuy Turbo Server running on port ${PORT} (${MODEL_FALLBACK_CHAIN.join(' -> ')})`);
});
