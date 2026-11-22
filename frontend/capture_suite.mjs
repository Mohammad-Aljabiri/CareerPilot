import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

const DIST_DIR = 'C:/Users/user/.gemini/antigravity-cli/brain/656557c9-9b51-4892-bf96-64988b3bb3cd/scratch/dist';
const OUT_DIR = 'C:/Users/user/.gemini/antigravity-cli/brain/656557c9-9b51-4892-bf96-64988b3bb3cd/screenshots';
const CHROME_PATH = 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';

if (!fs.existsSync(OUT_DIR)) {
  fs.mkdirSync(OUT_DIR, { recursive: true });
}

const baseHtml = fs.readFileSync(path.join(DIST_DIR, 'index.html'), 'utf8');

const SAMPLE_CHAT_MESSAGES = [
  {
    id: 'user-1',
    role: 'user',
    content: 'What do ML internships look for?',
    timestamp: Date.now() - 120000,
  },
  {
    id: 'bot-1',
    role: 'assistant',
    content: `**Takeaway:** Employers look for candidates with strong Python fundamentals, practical NLP and deep learning framework experience, and demonstrable project execution through GitHub or prior internships.\n\n• **Core Languages & Frameworks:** Python is universally required [1, 3], supplemented by experience in PyTorch or TensorFlow for neural network architectures [3, 4].\n• **Natural Language Processing:** Strong focus on voice recognition, conversational chatbots, and modern LLM orchestration [1, 4].\n• **Cloud & Infrastructure:** Working familiarity with AWS, GCP, or Azure infrastructure is mandatory for production deployments [5].\n• **Demonstrable Proof:** Companies prioritize active GitHub repositories and open-source contributions in lieu of formal tenure [5].`,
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
        excerpt: "Join our core research team developing next-generation multimodal architectures. Strong mathematical foundations in linear algebra and optimization."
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

const SAMPLE_CV_REPORT = {
  candidate_profile: {
    candidate_name: "Alex Morgan",
    experience_level: "Associate / Mid-Level",
    years_of_experience: 3,
    technical_skills: ["Python", "SQL", "Scikit-Learn"],
    tools_and_frameworks: ["PyTorch", "Docker", "FastAPI", "Git"],
    target_roles: ["Machine Learning Engineer", "AI Engineer", "Backend AI Developer"]
  },
  top_matches: [
    {
      job_id: 101,
      title: "Machine Learning Engineer",
      company_name: "Veritas AI Systems",
      location: "Austin, TX (Remote)",
      remote_allowed: true,
      fit_percentage: 84.5,
      match_score: 0.845,
      matched_skills: ["Python", "PyTorch", "Docker", "FastAPI", "SQL"],
      missing_skills: ["Kubernetes", "MLflow", "TensorRT"],
      required_skills: ["Python", "PyTorch", "Docker", "FastAPI", "SQL", "Kubernetes", "MLflow", "TensorRT"],
      section_snippet: "Build production ML pipelines and distributed inference systems.",
      recommendations: ["Gain experience containerizing models with Kubernetes and Helm.", "Practice MLflow experiment tracking and model registry workflows."],
      work_type: "Full-time",
      job_posting_url: "https://www.linkedin.com/jobs/view/101"
    },
    {
      job_id: 102,
      title: "AI Infrastructure Specialist",
      company_name: "Nexus Cloud Labs",
      location: "San Francisco, CA",
      remote_allowed: false,
      fit_percentage: 76.0,
      match_score: 0.760,
      matched_skills: ["Python", "Docker", "Git", "SQL"],
      missing_skills: ["AWS", "Terraform", "Go"],
      required_skills: ["Python", "Docker", "Git", "SQL", "AWS", "Terraform", "Go"],
      section_snippet: "Scale LLM training clusters and high-throughput evaluation endpoints.",
      recommendations: ["Add AWS cloud credentials or hands-on Terraform infrastructure code."],
      work_type: "Full-time",
      job_posting_url: "https://www.linkedin.com/jobs/view/102"
    }
  ],
  common_missing_skills: [["Kubernetes", 4], ["MLflow", 3], ["AWS", 3], ["Terraform", 2]],
  total_jobs_evaluated: 6804
};

const SAMPLE_CV_MESSAGES = [
  {
    id: 'user-cv',
    role: 'user',
    content: 'Uploaded resume for skills gap analysis: "Alex_Morgan_CV_2026.pdf" (Filtering: top 5 matches, remote only)',
    timestamp: Date.now() - 120000,
  },
  {
    id: 'bot-cv',
    role: 'assistant',
    content: 'Analyzed resume for Alex Morgan. Identified 2 matching positions across technical postings with deep skill fit breakdown.',
    timestamp: Date.now() - 60000,
    intent: 'cv_matching',
    cvReport: SAMPLE_CV_REPORT,
  }
];

const scenarios = [
  // 1. Q&A Empty State
  { id: 'qa_empty_light', theme: 'light', messages: [], tab: 'chat' },
  { id: 'qa_empty_dark', theme: 'dark', messages: [], tab: 'chat' },

  // 2. Q&A Active Chat with Sources Panel
  { id: 'qa_active_light', theme: 'light', messages: SAMPLE_CHAT_MESSAGES, tab: 'chat' },
  { id: 'qa_active_dark', theme: 'dark', messages: SAMPLE_CHAT_MESSAGES, tab: 'chat' },

  // 3. Resume Gap Analysis Dropzone
  { id: 'resume_dropzone_light', theme: 'light', messages: [], tab: 'resume' },
  { id: 'resume_dropzone_dark', theme: 'dark', messages: [], tab: 'resume' },

  // 4. Resume Gap Visualizer (with matches)
  { id: 'resume_matched_light', theme: 'light', messages: SAMPLE_CV_MESSAGES, tab: 'chat' },
  { id: 'resume_matched_dark', theme: 'dark', messages: SAMPLE_CV_MESSAGES, tab: 'chat' },

  // 5. Market Analytics
  { id: 'analytics_light', theme: 'light', messages: [], tab: 'analytics' },
  { id: 'analytics_dark', theme: 'dark', messages: [], tab: 'analytics' },

  // 6. Benchmark Modal
  { id: 'eval_light', theme: 'light', messages: [], tab: 'chat', openEval: true },
  { id: 'eval_dark', theme: 'dark', messages: [], tab: 'chat', openEval: true },
];

for (const sc of scenarios) {
  const scriptTag = `
    <script>
      (function() {
        window.__INITIAL_TAB = '${sc.tab}';
        localStorage.setItem('careerpilot_theme', '${sc.theme}');
        ${sc.theme === 'dark' ? "document.documentElement.classList.add('dark');" : "document.documentElement.classList.remove('dark');"}
        ${sc.messages.length > 0 ? `localStorage.setItem('careerpilot_messages', JSON.stringify(${JSON.stringify(sc.messages)}));` : "localStorage.removeItem('careerpilot_messages');"}
      })();

      window.addEventListener('DOMContentLoaded', () => {
        setTimeout(() => {
          ${sc.openEval ? "const bench = document.querySelector('button[title*=\"empirical\"]'); if (bench) bench.click();" : ""}
        }, 150);
      });
    </script>
  `;

  const html = baseHtml.replace('</head>', `${scriptTag}</head>`);
  const filename = `${sc.id}.html`;
  fs.writeFileSync(path.join(DIST_DIR, filename), html, 'utf8');

  // Capture at 1440px desktop
  const out1440 = path.join(OUT_DIR, `${sc.id}_1440.png`);
  console.log(`Capturing ${sc.id} @ 1440px...`);
  spawnSync(CHROME_PATH, [
    '--headless=new',
    '--no-sandbox',
    '--allow-file-access-from-files',
    '--hide-scrollbars',
    '--window-size=1440,900',
    `--screenshot=${out1440}`,
    `file:///${path.join(DIST_DIR, filename).replace(/\\/g, '/')}`,
  ]);

  // Capture at 390px mobile
  const out390 = path.join(OUT_DIR, `${sc.id}_390.png`);
  console.log(`Capturing ${sc.id} @ 390px...`);
  spawnSync(CHROME_PATH, [
    '--headless=new',
    '--no-sandbox',
    '--allow-file-access-from-files',
    '--hide-scrollbars',
    '--window-size=390,844',
    `--screenshot=${out390}`,
    `file:///${path.join(DIST_DIR, filename).replace(/\\/g, '/')}`,
  ]);
}

console.log('Capture suite complete!');
