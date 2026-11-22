import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const DIST_DIR = 'C:/Users/user/.gemini/antigravity-cli/brain/656557c9-9b51-4892-bf96-64988b3bb3cd/scratch/dist';
const OUT_DIR = 'C:/Users/user/.gemini/antigravity-cli/brain/656557c9-9b51-4892-bf96-64988b3bb3cd/screenshots';
const EDGE_PATH = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const PORT = 4188;

if (!fs.existsSync(OUT_DIR)) {
  fs.mkdirSync(OUT_DIR, { recursive: true });
}

const SAMPLE_MESSAGES = [
  {
    id: 'user-1',
    role: 'user',
    content: 'What do ML internships look for?',
    timestamp: Date.now() - 120000,
  },
  {
    id: 'bot-1',
    role: 'assistant',
    content: `**Takeaway:** Employers look for candidates with strong Python fundamentals, practical NLP and deep learning framework experience, and demonstrable project execution through GitHub or prior internships.\n\n• **Core Languages & Frameworks:** Python is universally required [1, 3], supplemented by experience in PyTorch or TensorFlow for neural network architectures [3, 4].\n• **Natural Language Processing:** Strong focus on voice recognition, conversational chatbots, and modern LLM orchestration [1, 4].\n• **Cloud & Infrastructure:** Working familiarity with AWS, GCP, or Azure infrastructure is mandatory for production deployments [5].\n• **Demonstrable Proof:** Companies prioritize active GitHub repositories and open-source contributions in lieu of formal years of tenure [5].`,
    timestamp: Date.now() - 60000,
    intent: 'hybrid_rag',
    citations: [
      {
        id: 1,
        title: "Artificial Intelligence Engineer Intern - Chatbot",
        company_name: "OTB English",
        location: "United States (Remote)",
        work_type: "Part-time / Internship",
        is_remote: true,
        job_posting_url: "https://www.linkedin.com/jobs/view/12345678",
        key_skills: ["Python", "NLP", "Machine Learning", "Neural Networks"],
        excerpt: "Strong programming skills in Python or other relevant languages. Demonstrated experience in building and implementing machine learning models. Proficiency in natural language processing (NLP)."
      },
      {
        id: 2,
        title: "Machine Learning Research Intern",
        company_name: "Cognitive AI Labs",
        location: "San Francisco, CA",
        work_type: "Full-time Internship",
        is_remote: false,
        min_salary: 85000,
        max_salary: 110000,
        currency: "USD",
        pay_period: "YEARLY",
        job_posting_url: "https://www.linkedin.com/jobs/view/23456789",
        key_skills: ["PyTorch", "Python", "Transformers", "Computer Vision"],
        excerpt: "Join our core research team developing next-generation multimodal architectures. Requires strong mathematical foundations in linear algebra and optimization."
      },
      {
        id: 3,
        title: "AI Engineer - Voice Systems",
        company_name: "OTB English",
        location: "Remote Allowed",
        work_type: "Internship",
        is_remote: true,
        job_posting_url: "https://www.linkedin.com/jobs/view/34567890",
        key_skills: ["NLP", "Voice Recognition", "Speech Synthesis", "Python"],
        excerpt: "Strong understanding of computer science and software development. Experience working with neural networks to develop NLP systems and voice recognition."
      },
      {
        id: 4,
        title: "Applied ML Engineer Intern",
        company_name: "DataStream Analytics",
        location: "Austin, TX",
        work_type: "Full-time",
        min_salary: 90000,
        max_salary: 120000,
        currency: "USD",
        pay_period: "YEARLY",
        job_posting_url: "https://www.linkedin.com/jobs/view/45678901",
        key_skills: ["Python", "Docker", "FastAPI", "SQL", "Scikit-Learn"],
        excerpt: "Build and deploy production scoring pipelines for real-time customer data. Docker containerization and CI/CD experience is a plus."
      },
      {
        id: 5,
        title: "Cloud Platform / Big Data Engineer",
        company_name: "Subaru Research and Development, Inc",
        location: "Michigan, United States",
        work_type: "Full-time",
        is_remote: false,
        job_posting_url: "https://www.linkedin.com/jobs/view/56789012",
        key_skills: ["AWS", "GCP", "Azure", "Python", "C++", "Big Data"],
        excerpt: "1-2 years previous automotive engineering experience including internship. Knowledge and/or certificate around AWS, GCP, or Azure is mandatory. Active Github page accepted."
      }
    ]
  }
];

const EVAL_SUMMARY_MOCK = {
  retrieval_benchmark: {
    mean_recall_at_5: 1.0,
    mean_precision_at_5: 0.62,
    mean_mrr: 0.917,
    reranker_hit_uplift: 0.8,
    total_queries: 10,
    latency_p50_ms: 82.4,
    latency_p95_ms: 124.1,
  },
  cv_benchmark: {
    mean_skill_f1: 0.988,
    precision: 0.994,
    recall: 0.984,
    mean_fit_percentage: 80.6,
    avg_latency_ms: 173.6,
    total_cvs: 20,
    seniority_breakdown: {
      junior_entry: 80.0,
      associate: 75.8,
      mid_senior: 84.1,
    },
  },
};

// Start static HTTP server
const server = http.createServer((req, res) => {
  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);
  
  if (url.pathname === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'healthy', service: 'CareerPilot', version: '0.1.0' }));
    return;
  }

  if (url.pathname === '/api/v1/eval/summary') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(EVAL_SUMMARY_MOCK));
    return;
  }

  let filePath = path.join(DIST_DIR, url.pathname === '/' ? 'index.html' : url.pathname);

  if (!fs.existsSync(filePath)) {
    filePath = path.join(DIST_DIR, 'index.html');
  }

  if (filePath.endsWith('index.html')) {
    let html = fs.readFileSync(filePath, 'utf8');
    
    // Inject state configuration script
    const theme = url.searchParams.get('theme') || 'light';
    const state = url.searchParams.get('state') || 'empty';
    const tab = url.searchParams.get('tab') || 'chat';

    const stateScript = `
      <script>
        (function() {
          localStorage.setItem('careerpilot_theme', '${theme}');
          ${theme === 'dark' ? "document.documentElement.classList.add('dark');" : "document.documentElement.classList.remove('dark');"}
          ${state === 'chat_active' ? `localStorage.setItem('careerpilot_messages', JSON.stringify(${JSON.stringify(SAMPLE_MESSAGES)}));` : "localStorage.removeItem('careerpilot_messages');"}
          window.__INITIAL_TAB = '${tab}';
        })();
      </script>
    `;

    // Also inject tab auto-selection trigger
    const tabSwitchScript = `
      <script>
        window.addEventListener('DOMContentLoaded', () => {
          setTimeout(() => {
            const tabs = document.querySelectorAll('nav[aria-label="Main Navigation"] button');
            if ('${tab}' === 'resume' && tabs[1]) tabs[1].click();
            if ('${tab}' === 'analytics' && tabs[2]) tabs[2].click();
            if ('${state}' === 'eval_open') {
              const benchBtn = document.querySelector('button[title*="empirical"]');
              if (benchBtn) benchBtn.click();
            }
          }, 150);
        });
      </script>
    `;

    html = html.replace('</head>', `${stateScript}${tabSwitchScript}</head>`);
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(html);
    return;
  }

  const ext = path.extname(filePath);
  const mimeTypes = {
    '.js': 'application/javascript',
    '.css': 'text/css',
    '.svg': 'image/svg+xml',
    '.png': 'image/png',
    '.woff2': 'font/woff2',
  };

  const contentType = mimeTypes[ext] || 'application/octet-stream';
  res.writeHead(200, { 'Content-Type': contentType });
  fs.createReadStream(filePath).pipe(res);
});

server.listen(PORT, '127.0.0.1', async () => {
  console.log(`Server listening at http://127.0.0.1:${PORT}`);

  const targets = [
    // 1. Job Q&A Empty State (1440px & 390px, Light & Dark)
    { name: '01_qa_empty_1440_light.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=light&state=empty`, w: 1440, h: 900 },
    { name: '02_qa_empty_1440_dark.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=dark&state=empty`, w: 1440, h: 900 },
    { name: '03_qa_empty_390_light.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=light&state=empty`, w: 390, h: 844 },
    { name: '04_qa_empty_390_dark.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=dark&state=empty`, w: 390, h: 844 },

    // 2. Job Q&A Active with Citations & Sources (1440px & 390px, Light & Dark)
    { name: '05_qa_active_1440_light.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=light&state=chat_active`, w: 1440, h: 960 },
    { name: '06_qa_active_1440_dark.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=dark&state=chat_active`, w: 1440, h: 960 },
    { name: '07_qa_active_390_light.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=light&state=chat_active`, w: 390, h: 844 },
    { name: '08_qa_active_390_dark.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=dark&state=chat_active`, w: 390, h: 844 },

    // 3. Resume Gap Analysis (1440px & 390px, Light & Dark)
    { name: '09_resume_1440_light.png', url: `http://127.0.0.1:${PORT}/?tab=resume&theme=light`, w: 1440, h: 900 },
    { name: '10_resume_1440_dark.png', url: `http://127.0.0.1:${PORT}/?tab=resume&theme=dark`, w: 1440, h: 900 },
    { name: '11_resume_390_light.png', url: `http://127.0.0.1:${PORT}/?tab=resume&theme=light`, w: 390, h: 844 },

    // 4. Market Analytics (1440px & 390px, Light & Dark)
    { name: '12_analytics_1440_light.png', url: `http://127.0.0.1:${PORT}/?tab=analytics&theme=light`, w: 1440, h: 900 },
    { name: '13_analytics_1440_dark.png', url: `http://127.0.0.1:${PORT}/?tab=analytics&theme=dark`, w: 1440, h: 900 },

    // 5. Evaluation Benchmark Modal
    { name: '14_eval_modal_1440_light.png', url: `http://127.0.0.1:${PORT}/?tab=chat&theme=light&state=eval_open`, w: 1440, h: 900 },
  ];

  for (const t of targets) {
    const outFile = path.join(OUT_DIR, t.name);
    console.log(`Capturing ${t.name} (${t.w}x${t.h})...`);
    try {
      await execFileAsync(EDGE_PATH, [
        '--headless',
        '--disable-gpu',
        '--hide-scrollbars',
        `--window-size=${t.w},${t.h}`,
        `--screenshot=${outFile}`,
        t.url,
      ]);
      console.log(`Saved ${t.name}`);
    } catch (err) {
      console.error(`Error capturing ${t.name}:`, err.message);
    }
  }

  console.log('All screenshots completed!');
  server.close(() => process.exit(0));
});
