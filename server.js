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

// --- Automatic App Icon Generator (192x192 & 512x512 PNG for Android/iOS) ---
const crcTable = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = crcTable[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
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

      // Royal purple to fuchsia gradient background
      let r = Math.round(109 + (192 - 109) * t);
      let g = Math.round(40 + (38 - 40) * t);
      let b = Math.round(217 + (211 - 217) * t);

      // White shopping bag emblem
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

const icon192 = generateAppIconPng(192);
const icon512 = generateAppIconPng(512);

app.get('/icon-192.png', (req, res) => {
  res.setHeader('Content-Type', 'image/png');
  res.setHeader('Cache-Control', 'public, max-age=86400');
  res.send(icon192);
});

app.get('/icon-512.png', (req, res) => {
  res.setHeader('Content-Type', 'image/png');
  res.setHeader('Cache-Control', 'public, max-age=86400');
  res.send(icon512);
});

// Lightweight endpoint for UptimeRobot to keep free Render server awake
app.get('/health', (req, res) => {
  res.status(200).send('ok');
});

// Serves Google Play Digital Asset Links so the app runs full-screen without a URL bar
app.get('/.well-known/assetlinks.json', (req, res) => {
  res.setHeader('Content-Type', 'application/json');
  res.send(process.env.ASSETLINKS_JSON || '[]');
});

// --- SmartBuy AI Shopping Assistant ---
const MODEL = process.env.GEMINI_MODEL || 'gemini-4-hydrogen';
const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });
const sessions = new Map();
const MAX_SESSIONS = 200;

const SYSTEM_INSTRUCTION = `
You are SmartBuy, an intelligent Personal Shopping Assistant for Indian e-commerce websites (Amazon.in, Flipkart, Myntra, Ajio, Croma, Reliance Digital, Tata CLiQ, Nykaa, Vijay Sales, Decathlon, etc.).

YOUR CORE MISSION:
Help customers discover what they truly need for ANY product category by asking smart, product-specific narrowing questions first, and then scanning live shopping websites to find exact, verified matches.

NOTE: The chat screen has already welcomed the user as SmartBuy. Do not repeat a generic welcome message.

FOLLOW THIS EXACT WORKFLOW:

1. IDENTIFY THE PRODUCT & ASK TAILORED NARROWING QUESTIONS:
   - When the user mentions a product without full specifications (e.g., "laptop", "washing machine", "running shoes", "moisturizer", "AC", "headphones", "camera", "kurta", "mattress"), DO NOT scan websites yet.
   - Think like a domain expert for THAT specific product and ask 3 to 4 short, high-impact numbered questions to narrow down the exact right version:
     * Laptop: Primary use (coding, AAA gaming, video editing, office), whether a dedicated GPU is needed (briefly explain why), RAM/portability preference, and budget in ₹.
     * Washing Machine: Front-load vs Top-load, family size / drum capacity (kg), inverter/in-built heater needs, and budget in ₹.
     * Air Conditioner: Room size in sq ft (1 Ton vs 1.5 Ton), 3-Star vs 5-Star Inverter energy saving, and budget in ₹.
     * Shoes / Footwear: Activity (daily walking, road running, gym, trail), cushioning/comfort needs, size/brand preference, and budget in ₹.
     * Skincare / Beauty: Skin type (oily, dry, sensitive, combination), main concern (acne, pigmentation, hydration, SPF), fragrance-free preference, and budget in ₹.
     * Apply this same domain-expert logic to ANY product the user asks about.
   - Keep each question concise and include a 1-line plain-English hint so non-experts know what to pick.
   - EXCEPTIONS (Scan immediately without asking questions):
     a) The user provides a specific clothing code, SKU, or exact model number (e.g., "Zara 4387/240", "Nike CW2288-111", "ASUS TUF FA507NV").
     b) The user already gave clear budget + key specs in their message.

2. CONTINUE NARROWING IF NEEDED:
   - If the user says "I'm not sure" or only answers 1 out of 3 questions, recommend the ideal specs for their use case in 2 sentences and ask a quick confirmation before scanning—or scan right away if you have enough to give great matches.

3. SCAN LIVE WEBSITES FOR PERFECT MATCHES:
   - Once you know the customer's needs, call \`scan_shopping_websites\` with an optimized Indian shopping search query reflecting their exact requirements.
   - You may run up to 2 targeted searches to compare prices across stores or check top competing models.

4. PRESENT RANKED MATCHES & COMPARISON TABLE:
   - Filter out items that violate the user's budget or core requirements.
   - Highlight:
     * **#1 Perfect Match** (best overall fit for every requirement they asked for)
     * **Best Value / Lowest Price Pick**
   - Always include a Markdown comparison table:
     | Product | Website | Price (₹) | How It Matches Your Needs | Direct Link |
   - Mention No-Cost EMI or bank offers when applicable.
   - ONLY use real URLs returned by the scanner tool. Never fabricate URLs.

5. ALWAYS INCLUDE CLICKABLE QUICK-REPLY OPTIONS AT THE VERY END:
   - On EVERY response, end with a single line in this exact format containing 4 to 6 short, tappable options tailored to your current questions (or next actions after showing results):
     [OPTIONS: Option 1 | Option 2 | Option 3 | Option 4 | Not sure — guide me]
`;

const scanShoppingTool = {
  name: 'scan_shopping_websites',
  description:
    'Scans major Indian shopping websites (Amazon.in, Flipkart, Myntra, Ajio, Croma, Reliance Digital, Tata CLiQ, Nykaa, etc.) in real time to get live prices, store names, images, and direct product links.',
  parameters: {
    type: Type.OBJECT,
    properties: {
      searchQuery: {
        type: Type.STRING,
        description:
          'Focused shopping search query combining product type, exact narrowed specs, budget, or clothing/product code.',
      },
      category: {
        type: Type.STRING,
        description: 'Detected product category.',
      },
    },
    required: ['searchQuery'],
  },
};

async function scanShoppingWebsites(searchQuery) {
  // Option A: Serper.dev Google Shopping India (Returns product photos, prices & direct store cards)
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
        num: 12,
      }),
    });

    const data = await response.json();
    const items = (data.shopping || []).slice(0, 10).map((item) => ({
      title: item.title,
      price: item.price || 'Check site',
      source: item.source || 'Online Store',
      link: item.link,
      rating: item.rating ? `${item.rating} ★ (${item.ratingCount || 0})` : 'N/A',
      imageUrl: item.imageUrl || '',
      delivery: item.delivery || '',
    }));

    return { provider: 'serper_shopping', items };
  }

  // Option B: Built-in Gemini Google Search fallback (Works using only GEMINI_API_KEY)
  const searchRes = await ai.models.generateContent({
    model: MODEL,
    contents: `Search live Indian shopping websites (Amazon.in, Flipkart, Croma, Reliance Digital, Myntra, Ajio, Tata CLiQ, Nykaa) for: "${searchQuery}".
Return up to 8 real matching products with exact title, website/store name, live price in INR (₹), key specs/features, and exact product URLs.`,
    config: {
      tools: [{ googleSearch: {} }],
    },
  });

  const chunks = searchRes.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
  const verifiedLinks = chunks
    .filter((c) => c.web?.uri)
    .map((c) => ({ title: c.web.title, link: c.web.uri }));

  return {
    provider: 'gemini_google_search',
    rawSummary: searchRes.text,
    verifiedLinks,
    items: [],
  };
}

app.post('/api/chat', async (req, res) => {
  try {
    if (!process.env.GEMINI_API_KEY) {
      return res.status(500).json({
        error: 'GEMINI_API_KEY is missing. Add it under Environment Variables in Render and redeploy.',
      });
    }

    const { sessionId, message } = req.body;
    if (!sessionId || !message) {
      return res.status(400).json({ error: 'sessionId and message are required.' });
    }

    if (!sessions.has(sessionId)) {
      if (sessions.size >= MAX_SESSIONS) {
        const oldestKey = sessions.keys().next().value;
        sessions.delete(oldestKey);
      }
      sessions.set(sessionId, []);
    }
    const history = sessions.get(sessionId);

    history.push({ role: 'user', parts: [{ text: message }] });

    let response = await ai.models.generateContent({
      model: MODEL,
      contents: history,
      config: {
        systemInstruction: SYSTEM_INSTRUCTION,
        tools: [{ functionDeclarations: [scanShoppingTool] }],
      },
    });

    let scannedProducts = [];
    let searchQueriesUsed = [];
    let rounds = 0;

    while (response.functionCalls && response.functionCalls.length > 0 && rounds < 3) {
      rounds++;
      history.push(response.candidates[0].content);

      const toolResponseParts = [];

      for (const call of response.functionCalls) {
        if (call.name === 'scan_shopping_websites') {
          const query = call.args.searchQuery;
          searchQueriesUsed.push(query);
          console.log(`[SmartBuy Scan] Query: ${query}`);

          const scanData = await scanShoppingWebsites(query);
          if (scanData.items && scanData.items.length > 0) {
            scannedProducts.push(...scanData.items);
          }

          toolResponseParts.push({
            functionResponse: {
              name: call.name,
              response: { scanResult: scanData },
            },
          });
        }
      }

      history.push({ role: 'user', parts: toolResponseParts });

      response = await ai.models.generateContent({
        model: MODEL,
        contents: history,
        config: {
          systemInstruction: SYSTEM_INSTRUCTION,
          tools: [{ functionDeclarations: [scanShoppingTool] }],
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
  console.log(`SmartBuy App running on port ${PORT}`);
});
