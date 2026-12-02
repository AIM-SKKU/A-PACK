window.PAPER = {
  themeColor: "#072A60",
  title: "Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-Modal Token Compression",
  tagline: "Keep audio before the LLM, prune audio and video inside it. A training-free compressor that keeps 97.0% of full-token accuracy with about 78% fewer prefill FLOPs on Qwen2.5-Omni-7B.",
  "og-image": "assets/og-image.png",
  // Pending blocks (Fig. 5, Table S2, quantization, serving engine, qualitative maps) stay hidden until their values exist.
  hidePending: true,
  lab: {
    name: "AIM Lab", url: "https://aim.skku.edu/",
    logo: "assets/aim-mark.png", logoDark: "assets/aim-mark-dark.png",
    partners: [
      { image: "assets/logos/skku-signature.svg", alt: "Sungkyunkwan University", url: "https://www.skku.edu/", className: "logo-skku" },
      { image: "assets/logos/ku-logotype-en.svg", alt: "Korea University", url: "https://www.korea.ac.kr/", className: "logo-ku" }
    ]
  },
  authors: [
    { name: "Kyeongyoon Lee", affiliations: [1], url: "https://yooonlee.github.io/" },
    { name: "Hongyeob Kim", affiliations: [2], url: "https://redleaf-kim.github.io/" },
    { name: "Youngeun Kim", affiliations: [3], url: "https://lotusroot-kim.github.io/research_homepage" },
    { name: "Sungeun Hong", affiliations: [2], note: "*", url: "https://www.csehong.com/" }
  ],
  affiliations: ["Department of Immersive Media Engineering, Sungkyunkwan University", "Department of Artificial Intelligence Convergence, Sungkyunkwan University", "School of Electrical Engineering, Korea University"],
  authorNote: "* Corresponding author",
  venue: { name: "AAAI", year: "2027" },
  // Buttons without a URL are not rendered. Fill in the arXiv link, the public code repository and the poster when they exist.
  resources: [
    { label: "Paper", icon: "paper", url: "", pendingLabel: "Soon", primary: true },
    { label: "Code", icon: "code", url: "", pendingLabel: "Soon" }
  ],
  heroFigures: [],
  credits: [
    { label: "Frames in the motivation clip are illustrative." },
  ],
  sectionFiles: [
    "sections/motivation.js",
    "sections/abstract.js",
    "sections/method.js",
    "sections/results.js",
    "sections/quantization.js",
    "sections/serving.js",
    "sections/qualitative.js",
    "sections/citation.js"
  ]
};
