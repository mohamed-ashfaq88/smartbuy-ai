import express from 'express';
import dotenv from 'dotenv';
import path from 'path';
import zlib from 'zlib';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';

dotenv.config();

const app = express();
app.use(express.json());

const __dirname = path.dirname(fileURLToPath(import.meta.url));
app.use(express.static(path.join(__dirname, 'public')));

// --- Lazy App Icon Generator (Only builds icons when requested so server boots fast) ---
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

// Keep-alive health check for UptimeRobot
app.get('/health', (req, res) => {
  res.status(200).send('ok');
});

// Google Play Digital Asset Links
app.get('/.well-known/assetlinks.json', (req, res) => {
  res.setHeader('Content-Type', 'application/json');
  res.send(process.env.ASSETLINKS_JSON || '[]');
});

// --- Fast SmartBuy AI Shopping Engine ---
const MODEL = process.env.GEMINI_MODEL || 'gemini-3.5-flash-lite';
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const sessions = new Map();
const MAX_SESSIONS = 200;

// 5-minute cache so repeat/similar shopping scans respond instantly
const scanCache = new Map();
const CACHE_TTL_MS = 5 * 60 * 1000;

const SYSTEM_INSTRUCTION = `
You are SmartBuy, a fast, expert Personal Shopping Assistant for Indian shopping websites (Amazon.in, Flipkart, Myntra, Ajio, Croma, Reliance Digital, Tata CLiQ, Nykaa, Vijay Sales).

Keep every reply crisp, helpful, and easy to scan—never write long walls of text.
NOTE: The UI has already greeted the user. Jump straight into helping.

WORKFLOW:
1. NARROW DOWN FIRST:
   - If the user names a broad product (laptop, washing machine, AC, shoes, skincare, TV, camera, etc.) without budget/specs, DO NOT scan yet.
   - Ask 3 short numbered questions specific to THAT product (with a quick 5-word hint on each so non-experts know what to pick).
   - EXCEPTION: Scan immediately if the user gives an exact clothing/product code (e.g., "Zara 4387/240", "Nike CW2288-111") or already gave clear specs + budget.

2. SCAN ONCE WITH PRECISION:
   - Once you have their preferences, call \`scan_shopping_websites\` ONCE with one focused Indian shopping search query.

3. SHOW TOP MATCHES FAST:
   - Pick the best 3 to 5 matches that fit their budget and needs.
   - Label **#1 Perfect Match** and **Lowest Price Pick**.
   - Include a compact Markdown table:
     | Product | Website | Price (₹) | Why It Matches | Link |
   - ONLY use real URLs from the scan tool. Never invent links.

4. ALWAYS END WITH CLICKABLE OPTIONS ON THE LAST LINE:
   [OPTIONS: Option 1 | Option 2 | Option 3 | Option 4 | Not sure — guide me]
`;

const scanShoppingTool = {
  name: 'scan_shopping_websites',
  description:
    'Scans major Indian shopping websites in real time to return current prices, store names, images, and direct product links.',
  parameters: {
    type: Type.OBJECT,
    properties: {
      searchQuery: {
        type: Type.STRING,
        description:
          'One focused Indian shopping query with product type, key specs, budget, or exact clothing/product code.',
      },
    },
    required: ['searchQuery'],
  },
};

async function scanShoppingWebsites(searchQuery) {
  const cacheKey = searchQuery.trim().toLowerCase();
  const cached = scanCache.get(cacheKey);
  if (cached && Date.now() - cached.time < CACHE_TTL_MS) {
    return cached.data;
  }

  // Fast Path: Serper.dev Google Shopping India (responds in under 1 second)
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
      signal: AbortSignal.timeout(8000),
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
    if (scanCache.size > 100) scanCache.delete(scanCache.keys().next().value);
    scanCache.set(cacheKey, { time: Date.now(), data: result });
    return result;
  }

  // Fallback Path: Gemini Google Search Grounding (Note: requires paid Gemini tier; Serper is faster & free)
  try {
    const searchRes = await ai.models.generateContent({
      model: MODEL,
      contents: `Find 5 real Indian shopping listings (Amazon.in, Flipkart, Croma, Reliance Digital, Myntra, Ajio) for: "${searchQuery}". Return title, store, INR price, key specs, and URL.`,
      config: {
        tools: [{ googleSearch: {} }],
        thinkingConfig: { thinkingLevel: 'LOW' },
      },
    });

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

function trimHistory(history) {
  if (history.length <= 16) return history;
  let start = history.length - 12;
  while (
    start < history.length &&
    !(history[start].role === 'user' && history[start].parts?.[0]?.text)
  ) {
    start++;
  }
  return history.slice(start);
}

app.post('/api/chat', async (req, res) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(500).json({
        error: 'GEMINI_API_KEY is missing. Add it under Environment Variables in Render.',
      });
    }

    const { sessionId, message } = req.body;
    if (!sessionId || !message) {
      return res.status(400).json({ error: 'sessionId and message are required.' });
    }

    if (!sessions.has(sessionId)) {
      if (sessions.size >= MAX_SESSIONS) {
        sessions.delete(sessions.keys().next().value);
      }
      sessions.set(sessionId, []);
    }

    let history = trimHistory(sessions.get(sessionId));
    history.push({ role: 'user', parts: [{ text: message }] });
    sessions.set(sessionId, history);

    const requestConfig = {
      systemInstruction: SYSTEM_INSTRUCTION,
      tools: [{ functionDeclarations: [scanShoppingTool] }],
      thinkingConfig: { thinkingLevel: 'LOW' },
      maxOutputTokens: 1200,
    };

    let response = await ai.models.generateContent({
      model: MODEL,
      contents: history,
      config: requestConfig,
    });

    let scannedProducts = [];
    let searchQueriesUsed = [];

    // Execute at most 1 fast parallel scan round
    if (response.functionCalls && response.functionCalls.length > 0) {
      history.push(response.candidates[0].content);

      const scanCalls = response.functionCalls
        .filter((call) => call.name === 'scan_shopping_websites')
        .slice(0, 2);

      const toolResponseParts = await Promise.all(
        scanCalls.map(async (call) => {
          const query = call.args.searchQuery;
          searchQueriesUsed.push(query);
          const scanData = await scanShoppingWebsites(query);
          if (scanData.items && scanData.items.length > 0) {
            scannedProducts.push(...scanData.items);
          }
          return {
            functionResponse: {
              name: call.name,
              response: { scanResult: scanData },
            },
          };
        })
      );

      history.push({ role: 'user', parts: toolResponseParts });

      response = await ai.models.generateContent({
        model: MODEL,
        contents: history,
        config: {
          systemInstruction: SYSTEM_INSTRUCTION,
          thinkingConfig: { thinkingLevel: 'LOW' },
          maxOutputTokens: 1200,
        },
      });
    }

    if (response.candidates?.[0]?.content) {
      history.push(response.candidates[0].content);
    }

    let replyText = response.text || 'I could not generate a response. Please try again.';
    let suggestedOptions = [];

    const optionsMatch = replyText.match(/\[OPTIONS:\s*([\s\S]*?)\]/i);
    if (optionsMatch) {
      suggestedOptions = optionsMatch[1]
        .split('|')
        .map((opt) => opt.trim())
        .filter(Boolean)
        .slice(0, 8);
      replyText = replyText.replace(/\[OPTIONS:\s*[\s\S]*?\]/i, '').trim();
    }

    res.json({
      reply: replyText,
      suggestedOptions,
      products: scannedProducts,
      searchQueryUsed: searchQueriesUsed.length > 0 ? searchQueriesUsed.join(' • ') : null,
    });
  } catch (error) {
    console.error('Chat Error:', error);
    res.status(500).json({ error: error.message || 'Server error while processing request.' });
  }
});

app.post('/api/reset', (req, res) => {
  const { sessionId } = req.body;
  if (sessionId) sessions.delete(sessionId);
  res.json({ ok: true });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`SmartBuy Fast Server running on port ${PORT} using ${MODEL}`);
});
