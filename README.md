# Saudi-Healthcare-Multi-Lingual-Sentiment-Auditor
I built an end-to-end AI system that reads thousands of bilingual Google Maps reviews, understands the emotion behind the Saudi dialect, and transforms "messy" comments into a strategic map for hospital management.
 The Saudi Healthcare Multi-Lingual Sentiment Auditor. 

The Inspiration:
There is a massive demand in the Saudi market (especially in Riyadh) for AI systems that can accurately understand and analyze the Saudi Dialect. While general AI models often struggle with local nuances, I took on the challenge to build a specialized pipeline that handles "Real Saudi Talk" in one of the most critical sectors: Healthcare.

Why Sentiment Analysis?
In the healthcare sector, numbers (ratings) don't tell the whole story. A 5-star rating could hide a complaint about waiting times, and a 1-star could be about a minor parking issue. To truly understand the "Patient Voice," we need to go beyond stars and analyze the actual sentiment behind their words.

➜ The Case Study: Competitive Excellence on King Road, Jeddah
I performed a deep-dive competitive analysis between two of the most prominent modern healthcare leaders in Jeddah: King's College Hospital London, Jeddah and Al Salama Hospital Located in the highly competitive hub of King Road, these "Tier 1" institutions represent a perfect benchmark for comparing International Healthcare Standards vs. Top-tier Modern Local Expertise.

➜ Targeted Insight: The Insurance Friction Analysis
I engineered a dedicated layer to analyze one of the most sensitive topics in the industry: Insurance Approvals & Coverage. By filtering keywords like (Bupa, Tawuniya, Approvals), the system revealed that even if overall satisfaction is high, insurance-related feedback often shows significant friction (Sentiment Score: -0.056). This allows management to pinpoint specific administrative bottlenecks.

➜ Technical Highlights (The Engineering Behind the Project):
To ensure 90%+ precision, I architected a Production-Grade NLP Pipeline:
• Dual-Model Architecture: A dynamic routing system using CAMeL-BERT for Saudi dialects and RoBERTa for English feedback
• Advanced Arabic Preprocessing: A custom engine for normalization, tashkeel removal, and noise reduction using Regex
• Hugging Face Integration: Leveraged state-of-the-art transformers for a scalable and research-backed system.
• Statistical Fairness: Implemented normalization logic to ensure fair comparisons between hospitals with different sample sizes
• Interactive Dashboard: Deployed a professional Bilingual Dashboard (Streamlit/Plotly) featuring automated Topic Modeling

This AI solution bridges the gap between public data and strategic decision-making, supporting Saudi Vision 2030’s digital goals.
