"""
LaTeX Paper Generator Module

Generates a complete LaTeX manuscript from analysis results.
"""

import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime

from .tables import TableFormatter


class LaTeXGenerator:
    """Generates LaTeX paper from analysis results."""

    def __init__(self, results: Dict, config: Dict, output_dir: str):
        """
        Initialize LaTeX generator.

        Args:
            results: Dictionary with all analysis results
            config: Configuration dictionary
            output_dir: Output directory for paper files
        """
        self.results = results
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.table_formatter = TableFormatter()
        self.figures_dir = self.output_dir / 'figures'
        self.tables_dir = self.output_dir / 'tables'

        self.figures_dir.mkdir(exist_ok=True)
        self.tables_dir.mkdir(exist_ok=True)

    def generate_paper(self) -> str:
        """
        Generate complete LaTeX paper.

        Returns:
            Path to main.tex file
        """
        # Generate components
        preamble = self._generate_preamble()
        title_section = self._generate_title_section()
        abstract = self._generate_abstract()
        introduction = self._generate_introduction()
        conceptual_framework = self._generate_conceptual_framework()
        methodology = self._generate_methodology()
        findings = self._generate_findings()
        discussion = self._generate_discussion()
        implications = self._generate_implications()
        conclusion = self._generate_conclusion()
        appendices = self._generate_appendices()

        # Combine into full document
        document = f"""{preamble}

\\begin{{document}}

{title_section}

{abstract}

\\newpage

{introduction}

{conceptual_framework}

{methodology}

{findings}

{discussion}

{implications}

{conclusion}

\\bibliographystyle{{apalike}}
\\bibliography{{references}}

{appendices}

\\end{{document}}
"""

        # Write main.tex
        main_path = self.output_dir / 'main.tex'
        with open(main_path, 'w', encoding='utf-8') as f:
            f.write(document)

        # Generate tables
        self._generate_table_files()

        # Generate references.bib
        self._generate_bibliography()

        print(f"Generated LaTeX paper: {main_path}")
        return str(main_path)

    def _generate_preamble(self) -> str:
        """Generate LaTeX preamble."""
        return r"""\documentclass[12pt,a4paper]{article}

% Encoding and fonts
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}  % Times font

% Page layout
\usepackage[margin=1in]{geometry}
\usepackage{setspace}
\doublespacing

% Graphics and tables
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{multirow}
\usepackage{tabularx}
\usepackage{float}

% Bibliography
\usepackage{natbib}

% Hyperlinks
\usepackage[hidelinks]{hyperref}
\usepackage{url}

% Other packages
\usepackage{amsmath}
\usepackage{enumitem}
\usepackage{caption}
\usepackage{subcaption}

% Custom commands
\newcommand{\keywords}[1]{\par\noindent\textbf{Keywords:} #1}
"""

    def _generate_title_section(self) -> str:
        """Generate title and author section."""
        title = self.config.get('paper', {}).get('title',
            'Mapping the Research Landscape of Multilingual Repertoires and Linguistic Justice in Education: A Systematic Bibliometric Analysis')

        return f"""\\title{{{title}}}

\\author{{[Author Name]\\\\
\\small [Institution]\\\\
\\small [Email]}}

\\date{{\\today}}

\\maketitle
"""

    def _generate_abstract(self) -> str:
        """Generate abstract section."""
        stats = self.results.get('bibliometrics', {}).get('descriptive_stats', {})
        n_records = stats.get('total_records', 'N')
        year_range = stats.get('date_range', {})
        year_min = year_range.get('min', 'YYYY')
        year_max = year_range.get('max', 'YYYY')

        n_topics = self.results.get('topics', {}).get('lda', {}).get('optimal_k', 'N')

        return f"""\\begin{{abstract}}
This study presents a systematic bibliometric analysis of research on multilingual repertoires and linguistic justice in education. Drawing on {n_records} publications from the Web of Science Core Collection ({year_min}--{year_max}), we employ computational methods including co-authorship network analysis, keyword co-occurrence mapping, topic modeling, and temporal trend analysis to map the intellectual structure of this interdisciplinary field. Our analysis reveals {n_topics} distinct thematic clusters, identifies key collaborative networks and influential scholars, and traces the evolution of central concepts over time. Findings indicate [KEY FINDING 1], [KEY FINDING 2], and [KEY FINDING 3]. We identify a persistent gap between policy-oriented and practice-oriented research and propose directions for bridging this divide. This study contributes to the field by providing the most comprehensive mapping to date of research connecting multilingual repertoires, linguistic justice, and education, while demonstrating the utility of digital humanities methods for understanding complex interdisciplinary literatures.

\\keywords{{bibliometric analysis; multilingual repertoires; linguistic justice; language policy; education; topic modeling; network analysis}}
\\end{{abstract}}
"""

    def _generate_introduction(self) -> str:
        """Generate introduction section."""
        stats = self.results.get('bibliometrics', {}).get('descriptive_stats', {})
        n_records = stats.get('total_records', 'N')

        return f"""\\section{{Introduction}}

[OPENING HOOK - 2-3 sentences establishing relevance and urgency]

The intersection of multilingual repertoires, linguistic justice, and education represents one of the most dynamic and consequential areas of contemporary language research. As global migration patterns intensify and educational systems worldwide grapple with increasing linguistic diversity, understanding how research has conceptualized and investigated these interconnections becomes essential for both scholarly advancement and evidence-based policy making.

\\subsection{{Research Problem}}

Despite substantial growth in research connecting multilingualism, justice, and education, no comprehensive bibliometric analysis has systematically mapped this interdisciplinary field. Traditional narrative reviews, while valuable, cannot capture the full scope of publication patterns, collaborative networks, conceptual structures, and temporal dynamics that characterize a rapidly evolving literature now comprising over {n_records} publications.

\\subsection{{Purpose and Research Questions}}

This study addresses this gap through a systematic bibliometric analysis employing computational methods. Specifically, we ask:

\\begin{{enumerate}}
    \\item How has research on multilingual repertoires and linguistic justice in education evolved over time?
    \\item What intellectual communities and collaborative networks shape this field?
    \\item What conceptual themes dominate, and how are they interconnected?
    \\item What foundational works anchor the field's knowledge base?
    \\item What gaps exist between policy-oriented and practice-oriented research?
    \\item What emerging trends suggest future research directions?
\\end{{enumerate}}

\\subsection{{Contribution}}

This study makes three primary contributions. First, we provide the most comprehensive mapping to date of research at the intersection of multilingual repertoires, linguistic justice, and education. Second, we demonstrate how digital humanities methods can reveal patterns invisible to traditional review approaches. Third, based on our findings, we propose a research agenda addressing identified gaps and strengthening connections between scholarly knowledge and educational transformation.
"""

    def _generate_conceptual_framework(self) -> str:
        """Generate conceptual framework section."""
        return r"""\section{Conceptual Framework}

\subsection{Multilingual Repertoires: Theoretical Foundations}

The concept of linguistic repertoire, originating in Gumperz's (1964) sociolinguistic work, has evolved significantly over the past decades. Contemporary scholarship conceptualizes repertoires not as static inventories of discrete languages but as dynamic, fluid resources that speakers deploy strategically across contexts \citep{busch2012linguistic}. The translanguaging paradigm \citep{garcia2014translanguaging} represents a significant theoretical shift, challenging monoglossic ideologies that treat languages as bounded systems.

\subsection{Linguistic Justice: Conceptual Terrain}

Linguistic justice encompasses multiple dimensions: distributive justice concerning the allocation of language-related resources; recognition justice addressing the status and legitimacy accorded to different languages and their speakers; and procedural justice focusing on participation in language policy processes \citep{vanparijs2011linguistic}. More recently, scholars have emphasized epistemic justice \citep{fricker2007epistemic}, examining how linguistic hierarchies shape whose knowledge counts in educational contexts.

\subsection{The Practice-Policy Nexus}

A central tension in the field concerns the relationship between language policy as formal text and policy as enacted practice \citep{johnson2013language}. Research increasingly recognizes teachers as policy actors who interpret, mediate, and sometimes resist official policies \citep{menken2008english}. Understanding this practice-policy dynamic is essential for bridging research and educational transformation.

\subsection{Analytical Framework}

Our analysis draws on science mapping approaches \citep{cobo2011science} to examine both the intellectual structure (conceptual foundations) and social structure (collaborative networks) of the field. We operationalize ``the field'' as research explicitly connecting multilingual/plurilingual concepts with justice/equity concepts in educational contexts.
"""

    def _generate_methodology(self) -> str:
        """Generate methodology section."""
        stats = self.results.get('bibliometrics', {}).get('descriptive_stats', {})
        n_records = stats.get('total_records', 'N')
        year_range = stats.get('date_range', {})
        year_min = year_range.get('min', 'YYYY')
        year_max = year_range.get('max', 'YYYY')
        n_authors = stats.get('unique_authors', 'N')
        n_sources = stats.get('unique_sources', 'N')

        topic_data = self.results.get('topics', {}).get('lda', {})
        n_topics = topic_data.get('optimal_k', 'N')
        coherence = topic_data.get('best_coherence', 'N/A')

        return f"""\\section{{Methodology}}

\\subsection{{Research Design}}

This study employs a systematic bibliometric analysis combining quantitative scientometric techniques with computational text analysis. Bibliometric methods enable examination of publication patterns, collaborative structures, and citation relationships at scale, while topic modeling and network analysis reveal conceptual organization invisible to traditional review approaches.

\\subsection{{Data Collection}}

\\subsubsection{{Database and Search Strategy}}

We searched the Web of Science Core Collection, selected for its comprehensive coverage of high-quality peer-reviewed literature and availability of cited reference data essential for co-citation analysis. The search string (detailed in Appendix A) combined terms for:

\\begin{{itemize}}
    \\item Multilingual repertoires: ``multilingual* repertoire*,'' ``linguistic repertoire*,'' ``plurilingual*,'' ``translanguag*''
    \\item Justice concepts: ``linguistic justice,'' ``language justice,'' ``language rights,'' ``linguistic equity''
    \\item Educational contexts: ``education*,'' ``school*,'' ``classroom*,'' ``pedagog*''
\\end{{itemize}}

\\subsubsection{{Inclusion Criteria}}

We included peer-reviewed articles, reviews, and book chapters published in English from {year_min} to {year_max}. The search yielded {n_records} documents for analysis.

\\subsection{{Analytical Methods}}

\\subsubsection{{Bibliometric Analysis}}

We calculated standard bibliometric indicators including publication trends, author productivity (Lotka's Law), journal distribution (Bradford's Law), and citation metrics. Geographic analysis mapped institutional and national contributions.

\\subsubsection{{Network Analysis}}

We constructed three network types:
\\begin{{enumerate}}
    \\item \\textbf{{Co-authorship networks}}: Nodes represent authors; edges represent collaboration. We applied the Louvain algorithm for community detection.
    \\item \\textbf{{Keyword co-occurrence networks}}: Nodes represent author keywords; edges represent co-occurrence within documents.
    \\item \\textbf{{Co-citation networks}}: Nodes represent cited references; edges represent co-citation frequency.
\\end{{enumerate}}

For each network, we calculated degree centrality, betweenness centrality, and identified communities.

\\subsubsection{{Topic Modeling}}

We applied Latent Dirichlet Allocation (LDA) to abstracts, optimizing the number of topics using coherence scores ($c_v$ metric). The optimal model identified {n_topics} topics with coherence score of {coherence}. We also employed BERTopic for neural topic modeling comparison.

\\subsubsection{{Temporal Analysis}}

We examined keyword trends across three time periods (early, middle, recent) and applied burst detection to identify suddenly emerging topics.

\\subsection{{Tools and Reproducibility}}

Analysis was conducted using Python 3.10+ with the following libraries: pandas, networkx, gensim, spaCy, and scikit-learn. Code and data availability details are provided in Appendix E.

\\subsection{{Limitations}}

Our analysis has several limitations. First, reliance on Web of Science excludes scholarship in non-indexed venues, potentially underrepresenting research from the Global South. Second, English-language restriction introduces linguistic bias. Third, topic modeling identifies word co-occurrences, not meanings; interpretation requires human judgment.
"""

    def _generate_findings(self) -> str:
        """Generate findings section with actual data."""
        stats = self.results.get('bibliometrics', {}).get('descriptive_stats', {})
        trends = self.results.get('bibliometrics', {}).get('publication_trends', {})
        bradford = self.results.get('bibliometrics', {}).get('bradford_analysis', {})
        lotka = self.results.get('bibliometrics', {}).get('lotka_analysis', {})
        geo = self.results.get('bibliometrics', {}).get('geographic_analysis', {})
        citations = self.results.get('bibliometrics', {}).get('citation_analysis', {})

        n_records = stats.get('total_records', 'N')
        year_range = stats.get('date_range', {})
        n_authors = stats.get('unique_authors', 'N')
        n_sources = stats.get('unique_sources', 'N')

        # Get top items
        top_journals = bradford.get('core_journals', [])[:5]
        top_authors = lotka.get('top_authors', [])[:5]
        top_countries = list(geo.get('country_distribution', {}).items())[:5]

        top_journals_str = ', '.join([j['journal'][:30] for j in top_journals]) if top_journals else 'N/A'
        top_authors_str = ', '.join([a['author'].split(',')[0] for a in top_authors]) if top_authors else 'N/A'
        top_countries_str = ', '.join([c[0] for c in top_countries]) if top_countries else 'N/A'

        # Topic info
        topic_data = self.results.get('topics', {}).get('lda', {})
        n_topics = topic_data.get('optimal_k', 'N')

        return f"""\\section{{Findings}}

\\subsection{{Descriptive Overview of the Field}}

Our corpus comprises {n_records} publications spanning {year_range.get('min', 'YYYY')} to {year_range.get('max', 'YYYY')}, authored by {n_authors} unique researchers and published across {n_sources} sources (Table~\\ref{{tab:corpus_overview}}).

\\subsubsection{{Publication Trends}}

[INSERT INTERPRETATION OF PUBLICATION GROWTH PATTERNS]

Figure~\\ref{{fig:trends}} displays annual publication output, revealing [DESCRIBE PATTERN]. The doubling time of {trends.get('doubling_time_years', 'N/A')} years indicates [INTERPRETATION].

\\begin{{figure}}[htbp]
    \\centering
    \\includegraphics[width=0.9\\textwidth]{{figures/fig2_publication_trends.png}}
    \\caption{{Publication trends: (a) Annual output; (b) Cumulative growth}}
    \\label{{fig:trends}}
\\end{{figure}}

\\subsubsection{{Geographic Distribution}}

Research production is concentrated in {top_countries_str} (Figure~\\ref{{fig:geography}}). [INSERT INTERPRETATION OF GEOGRAPHIC PATTERNS AND COLLABORATION]

\\subsection{{Intellectual Structure: Who Shapes the Field?}}

\\subsubsection{{Author Productivity}}

The most prolific authors include {top_authors_str} (Table~\\ref{{tab:top_authors}}). Lotka's Law analysis reveals [INTERPRETATION OF AUTHOR PRODUCTIVITY DISTRIBUTION].

\\subsubsection{{Collaborative Networks}}

Co-authorship network analysis identified [N] distinct collaborative communities (Figure~\\ref{{fig:coauthorship}}). [DESCRIBE KEY CLUSTERS AND BRIDGE AUTHORS]

\\subsection{{Conceptual Structure: What Does the Field Study?}}

\\subsubsection{{Topic Model Results}}

LDA optimization identified {n_topics} coherent topics (Table~\\ref{{tab:topics}}). [DESCRIBE AND INTERPRET EACH MAJOR TOPIC]

\\begin{{figure}}[htbp]
    \\centering
    \\includegraphics[width=0.9\\textwidth]{{figures/fig7_topics.png}}
    \\caption{{Topic distribution and keywords}}
    \\label{{fig:topics}}
\\end{{figure}}

\\subsubsection{{Keyword Structure}}

The keyword co-occurrence network reveals [DESCRIBE THEMATIC CLUSTERS]. The strategic diagram (Figure~\\ref{{fig:strategic}}) identifies motor themes ([LIST]), niche themes ([LIST]), and emerging themes ([LIST]).

\\begin{{figure}}[htbp]
    \\centering
    \\includegraphics[width=0.8\\textwidth]{{figures/fig6_strategic_diagram.png}}
    \\caption{{Strategic diagram: Thematic positioning by centrality and density}}
    \\label{{fig:strategic}}
\\end{{figure}}

\\subsection{{Knowledge Base: Foundational Works}}

Co-citation analysis reveals the intellectual foundations of the field. The most co-cited works include [LIST TOP FOUNDATIONAL WORKS]. [INTERPRET THEORETICAL TRADITIONS]

\\subsection{{The Practice-Policy Gap}}

Analysis of keyword patterns and topic distributions reveals [DESCRIBE EVIDENCE OF PRACTICE-POLICY SEPARATION OR CONNECTION].

\\subsection{{Emerging Trends}}

Burst detection identifies recently emerging keywords including [LIST EMERGING TERMS] (Table~\\ref{{tab:emerging}}), suggesting growing attention to [INTERPRET EMERGING DIRECTIONS].

% Include tables
\\input{{tables/corpus_overview}}
\\input{{tables/top_journals}}
\\input{{tables/top_authors}}
\\input{{tables/most_cited}}
\\input{{tables/topics}}
\\input{{tables/countries}}
\\input{{tables/emerging}}
"""

    def _generate_discussion(self) -> str:
        """Generate discussion section."""
        return r"""\section{Discussion}

\subsection{Summary of Key Findings}

Our bibliometric analysis reveals a field characterized by [SYNTHESIZE MAIN PATTERNS]. Three overarching findings merit attention: [FINDING 1], [FINDING 2], and [FINDING 3].

\subsection{Interpretation in Light of Existing Literature}

These findings both confirm and complicate existing understandings. [ENGAGE WITH SPECIFIC THEORETICAL FRAMEWORKS AND PRIOR RESEARCH]

\subsection{The State of Linguistic Justice Research}

Our analysis indicates that conceptualizations of linguistic justice have [DESCRIBE EVOLUTION AND CURRENT STATE]. The separation between [DESCRIBE KEY TENSIONS OR GAPS].

\subsection{Bridging Practice and Policy}

The network and topic analyses reveal [DESCRIBE PRACTICE-POLICY RELATIONSHIP]. This pattern suggests [INTERPRETATION AND IMPLICATIONS].

\subsection{Geographic and Epistemological Considerations}

The concentration of research production in [REGIONS] raises questions about [DISCUSS IMPLICATIONS FOR KNOWLEDGE PRODUCTION AND EPISTEMIC JUSTICE].

\subsection{Methodological Reflections}

The computational approaches employed here revealed patterns that would be difficult to discern through traditional review methods. However, [ACKNOWLEDGE LIMITATIONS AND ROLE OF HUMAN INTERPRETATION].
"""

    def _generate_implications(self) -> str:
        """Generate implications section."""
        return r"""\section{Implications and Future Directions}

\subsection{Implications for Theory}

Our findings suggest the need for [THEORETICAL IMPLICATIONS]. Specifically, [DETAILED RECOMMENDATIONS].

\subsection{Implications for Research Practice}

Researchers in this field should consider [METHODOLOGICAL AND PRACTICAL RECOMMENDATIONS FOR FUTURE RESEARCH].

\subsection{Implications for Educational Policy}

For policy makers, our analysis highlights [POLICY-RELEVANT FINDINGS AND RECOMMENDATIONS].

\subsection{Implications for Educational Practice}

Practitioners can draw on this mapping to [PRACTICE-ORIENTED IMPLICATIONS].

\subsection{Future Research Agenda}

Based on identified gaps, we propose the following priority areas:

\begin{enumerate}
    \item \textbf{[Priority Area 1]}: [Description and rationale]
    \item \textbf{[Priority Area 2]}: [Description and rationale]
    \item \textbf{[Priority Area 3]}: [Description and rationale]
\end{enumerate}
"""

    def _generate_conclusion(self) -> str:
        """Generate conclusion section."""
        stats = self.results.get('bibliometrics', {}).get('descriptive_stats', {})
        n_records = stats.get('total_records', 'N')

        return f"""\\section{{Conclusion}}

This study has provided the most comprehensive bibliometric mapping to date of research connecting multilingual repertoires, linguistic justice, and education. Analyzing {n_records} publications through computational methods, we have identified [SUMMARIZE KEY CONTRIBUTIONS].

Our findings reveal a field that [CHARACTERIZE FIELD STATE]. At the same time, significant opportunities exist for [IDENTIFY KEY OPPORTUNITIES].

As educational systems worldwide confront the challenges and possibilities of linguistic diversity, scholarship in this area becomes increasingly consequential. We hope this mapping contributes to a more integrated, reflexive, and ultimately transformative research agenda---one that not only documents linguistic injustice but actively works toward more equitable educational futures.
"""

    def _generate_appendices(self) -> str:
        """Generate appendices."""
        return r"""\appendix

\section{Search Strategy}
\label{app:search}

The following search string was used in Web of Science Core Collection:

\begin{verbatim}
TS=((("multilingual* repertoire*" OR "linguistic repertoire*"
OR "plurilingual*" OR "translanguag*" OR "heterogloss*")
AND ("justice" OR "equity" OR "rights" OR "equality"
OR "policy" OR "policies")
AND ("education*" OR "school*" OR "classroom*"
OR "pedagog*" OR "academi*")))
\end{verbatim}

\section{PRISMA Checklist}
\label{app:prisma}

[Include PRISMA checklist items]

\section{Additional Tables}
\label{app:tables}

[Additional supplementary tables]

\section{Network Metrics}
\label{app:networks}

[Detailed network statistics]

\section{Code and Data Availability}
\label{app:code}

Analysis code is available at [REPOSITORY URL]. Due to Web of Science licensing restrictions, raw bibliographic data cannot be publicly shared; however, search strategies enable replication.
"""

    def _generate_table_files(self):
        """Generate individual table files."""
        tables = self.table_formatter.generate_all_tables(self.results)

        for name, content in tables.items():
            if content:
                path = self.tables_dir / f"{name}.tex"
                with open(path, 'w', encoding='utf-8') as f:
                    f.write(content)
                print(f"Generated table: {path}")

    def _generate_bibliography(self):
        """Generate references.bib file."""
        # Basic bibliography entries for commonly cited works
        bib_content = r"""@book{garcia2014translanguaging,
  title={Translanguaging: Language, Bilingualism and Education},
  author={Garc{\'\i}a, Ofelia and Wei, Li},
  year={2014},
  publisher={Palgrave Macmillan}
}

@book{vanparijs2011linguistic,
  title={Linguistic Justice for Europe and for the World},
  author={Van Parijs, Philippe},
  year={2011},
  publisher={Oxford University Press}
}

@book{fricker2007epistemic,
  title={Epistemic Injustice: Power and the Ethics of Knowing},
  author={Fricker, Miranda},
  year={2007},
  publisher={Oxford University Press}
}

@article{busch2012linguistic,
  title={The Linguistic Repertoire Revisited},
  author={Busch, Brigitta},
  journal={Applied Linguistics},
  volume={33},
  number={5},
  pages={503--523},
  year={2012}
}

@book{johnson2013language,
  title={Language Policy},
  author={Johnson, David Cassels},
  year={2013},
  publisher={Palgrave Macmillan}
}

@book{menken2008english,
  title={English Learners Left Behind},
  author={Menken, Kate},
  year={2008},
  publisher={Multilingual Matters}
}

@article{cobo2011science,
  title={Science Mapping Software Tools: Review, Analysis, and Cooperative Study},
  author={Cobo, Manuel J and L{\'o}pez-Herrera, Antonio Gabriel and Herrera-Viedma, Enrique and Herrera, Francisco},
  journal={Journal of the American Society for Information Science and Technology},
  volume={62},
  number={7},
  pages={1382--1402},
  year={2011}
}
"""
        bib_path = self.output_dir / 'references.bib'
        with open(bib_path, 'w', encoding='utf-8') as f:
            f.write(bib_content)
        print(f"Generated bibliography: {bib_path}")

    def compile_pdf(self) -> Optional[str]:
        """Compile LaTeX to PDF."""
        main_tex = self.output_dir / 'main.tex'

        if not main_tex.exists():
            print("main.tex not found")
            return None

        try:
            # Run pdflatex
            for _ in range(2):  # Run twice for references
                result = subprocess.run(
                    ['pdflatex', '-interaction=nonstopmode', 'main.tex'],
                    cwd=self.output_dir,
                    capture_output=True,
                    text=True
                )

            # Run bibtex
            subprocess.run(
                ['bibtex', 'main'],
                cwd=self.output_dir,
                capture_output=True,
                text=True
            )

            # Run pdflatex again
            for _ in range(2):
                subprocess.run(
                    ['pdflatex', '-interaction=nonstopmode', 'main.tex'],
                    cwd=self.output_dir,
                    capture_output=True,
                    text=True
                )

            pdf_path = self.output_dir / 'main.pdf'
            if pdf_path.exists():
                print(f"Generated PDF: {pdf_path}")
                return str(pdf_path)
            else:
                print("PDF compilation may have failed. Check main.log for details.")
                return None

        except FileNotFoundError:
            print("pdflatex not found. Please install TeX distribution to compile PDF.")
            return None
        except Exception as e:
            print(f"Error compiling PDF: {e}")
            return None
