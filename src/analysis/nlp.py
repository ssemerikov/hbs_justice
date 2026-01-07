"""
NLP Analysis Module

Implements Named Entity Recognition, key phrase extraction, word embeddings,
and concordance (KWIC) analysis.
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from tqdm import tqdm

# spaCy
try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

# Gensim for Word2Vec
try:
    from gensim.models import Word2Vec
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False

# YAKE for keyphrase extraction
try:
    import yake
    HAS_YAKE = True
except ImportError:
    HAS_YAKE = False

# NLTK
try:
    import nltk
    from nltk.tokenize import word_tokenize, sent_tokenize
    from nltk.collocations import BigramAssocMeasures, BigramCollocationFinder
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False


class NLPAnalyzer:
    """NLP analysis for bibliometric texts."""

    def __init__(self, df: pd.DataFrame, config: Optional[Dict] = None):
        """
        Initialize NLP analyzer.

        Args:
            df: DataFrame with text columns
            config: Configuration dictionary
        """
        self.df = df
        self.config = config or {}
        self.results = {}
        self.models = {}

        # Load spaCy model
        if HAS_SPACY:
            model_name = self.config.get('spacy_model', 'en_core_web_sm')
            try:
                self.nlp = spacy.load(model_name)
            except OSError:
                print(f"Downloading spaCy model: {model_name}")
                spacy.cli.download(model_name)
                self.nlp = spacy.load(model_name)
        else:
            self.nlp = None

    def run_all_analyses(self) -> Dict:
        """Run all NLP analyses."""
        # Get abstracts
        if 'abstract_cleaned' in self.df.columns:
            abstracts = self.df['abstract_cleaned'].dropna().tolist()
        elif 'abstract' in self.df.columns:
            abstracts = self.df['abstract'].dropna().tolist()
        else:
            return {'error': 'No abstract column found'}

        if len(abstracts) < 10:
            return {'error': 'Too few abstracts for analysis'}

        print(f"Running NLP analysis on {len(abstracts)} abstracts...")

        # Named Entity Recognition
        if HAS_SPACY and self.nlp:
            print("Extracting named entities...")
            self.results['entities'] = self.extract_entities(abstracts)

        # Key phrase extraction
        if HAS_YAKE:
            print("Extracting key phrases...")
            self.results['keyphrases'] = self.extract_keyphrases(abstracts)

        # Word embeddings
        if HAS_GENSIM:
            print("Training word embeddings...")
            self.results['embeddings'] = self.train_embeddings(abstracts)

        # Concordance analysis
        print("Running concordance analysis...")
        self.results['concordance'] = self.concordance_analysis(abstracts)

        # Collocation analysis
        if HAS_NLTK:
            print("Finding collocations...")
            self.results['collocations'] = self.find_collocations(abstracts)

        return self.results

    def extract_entities(self, texts: List[str], max_texts: int = 1000) -> Dict:
        """Extract named entities using spaCy."""
        if not self.nlp:
            return {'error': 'spaCy not available'}

        # Limit for performance
        texts_sample = texts[:max_texts]

        entity_counts = {
            'ORG': Counter(),    # Organizations
            'GPE': Counter(),    # Geopolitical entities (countries, cities)
            'PERSON': Counter(), # People
            'NORP': Counter(),   # Nationalities, religious/political groups
            'LOC': Counter(),    # Non-GPE locations
            'EVENT': Counter(),  # Named events
            'WORK_OF_ART': Counter(),  # Titles of books, songs, etc.
        }

        for text in tqdm(texts_sample, desc="Extracting entities"):
            doc = self.nlp(text[:10000])  # Limit text length
            for ent in doc.ents:
                if ent.label_ in entity_counts:
                    # Normalize entity text
                    entity_text = ent.text.strip()
                    if len(entity_text) > 2:
                        entity_counts[ent.label_][entity_text] += 1

        # Format results
        results = {}
        for ent_type, counts in entity_counts.items():
            top_entities = counts.most_common(50)
            results[ent_type] = {
                'total_unique': len(counts),
                'top_entities': [{'entity': e, 'count': c} for e, c in top_entities]
            }

        # Aggregate geographic entities
        all_locations = Counter()
        all_locations.update(entity_counts['GPE'])
        all_locations.update(entity_counts['LOC'])
        results['ALL_LOCATIONS'] = {
            'total_unique': len(all_locations),
            'top_entities': [{'entity': e, 'count': c} for e, c in all_locations.most_common(50)]
        }

        return results

    def extract_keyphrases(self, texts: List[str], max_texts: int = 500) -> Dict:
        """Extract key phrases using YAKE."""
        if not HAS_YAKE:
            return {'error': 'yake not installed'}

        # YAKE extractor configuration
        kw_extractor = yake.KeywordExtractor(
            lan="en",
            n=3,  # max ngram size
            dedupLim=0.7,
            dedupFunc='seqm',
            windowsSize=1,
            top=20
        )

        # Aggregate keyphrases across documents
        all_keyphrases = Counter()
        doc_keyphrases = []

        texts_sample = texts[:max_texts]

        for text in tqdm(texts_sample, desc="Extracting keyphrases"):
            keywords = kw_extractor.extract_keywords(text)
            doc_kw = []
            for kw, score in keywords:
                kw_lower = kw.lower()
                all_keyphrases[kw_lower] += 1
                doc_kw.append({'phrase': kw_lower, 'score': round(score, 4)})
            doc_keyphrases.append(doc_kw[:10])

        # Get top keyphrases
        top_keyphrases = all_keyphrases.most_common(100)

        # Categorize by ngram size
        unigrams = [(k, c) for k, c in top_keyphrases if len(k.split()) == 1]
        bigrams = [(k, c) for k, c in top_keyphrases if len(k.split()) == 2]
        trigrams = [(k, c) for k, c in top_keyphrases if len(k.split()) >= 3]

        return {
            'top_keyphrases': [{'phrase': k, 'count': c} for k, c in top_keyphrases],
            'unigrams': [{'phrase': k, 'count': c} for k, c in unigrams[:30]],
            'bigrams': [{'phrase': k, 'count': c} for k, c in bigrams[:30]],
            'trigrams': [{'phrase': k, 'count': c} for k, c in trigrams[:30]],
            'total_unique': len(all_keyphrases),
            'documents_analyzed': len(texts_sample)
        }

    def train_embeddings(self, texts: List[str]) -> Dict:
        """Train Word2Vec embeddings on abstracts."""
        if not HAS_GENSIM:
            return {'error': 'gensim not installed'}

        # Tokenize texts
        tokenized = []
        for text in texts:
            tokens = text.lower().split()
            tokens = [t for t in tokens if t.isalpha() and len(t) > 2]
            tokenized.append(tokens)

        # Train Word2Vec
        model = Word2Vec(
            sentences=tokenized,
            vector_size=self.config.get('embedding_size', 100),
            window=self.config.get('window_size', 5),
            min_count=self.config.get('min_word_count', 5),
            workers=4,
            epochs=10,
            seed=self.config.get('random_seed', 42)
        )

        self.models['word2vec'] = model

        # Key terms to analyze
        key_terms = self.config.get('key_terms', [
            'justice', 'equity', 'translanguaging', 'repertoire',
            'policy', 'practice', 'multilingual', 'bilingual',
            'language', 'education', 'student', 'teacher'
        ])

        # Find similar words for key terms
        similarities = {}
        for term in key_terms:
            if term in model.wv:
                similar = model.wv.most_similar(term, topn=15)
                similarities[term] = [
                    {'word': w, 'similarity': round(s, 4)}
                    for w, s in similar
                ]

        # Semantic relationships
        relationships = []

        # Try some analogies
        analogy_tests = [
            ('policy', 'practice', 'theory'),
            ('teacher', 'student', 'classroom'),
            ('multilingual', 'bilingual', 'monolingual'),
        ]

        for w1, w2, w3 in analogy_tests:
            if all(w in model.wv for w in [w1, w2, w3]):
                try:
                    result = model.wv.most_similar(
                        positive=[w1, w3],
                        negative=[w2],
                        topn=5
                    )
                    relationships.append({
                        'analogy': f"{w1} - {w2} + {w3}",
                        'results': [{'word': w, 'score': round(s, 4)} for w, s in result]
                    })
                except Exception:
                    pass

        return {
            'vocabulary_size': len(model.wv),
            'vector_size': model.vector_size,
            'key_term_similarities': similarities,
            'semantic_relationships': relationships
        }

    def concordance_analysis(self, texts: List[str]) -> Dict:
        """Perform concordance (KWIC) analysis for key terms."""
        key_terms = self.config.get('key_terms', [
            'justice', 'equity', 'translanguaging', 'repertoire',
            'policy', 'practice'
        ])

        context_size = self.config.get('kwic_context_size', 50)

        results = {}

        for term in key_terms:
            concordances = []
            pattern = re.compile(rf'\b{term}\w*\b', re.IGNORECASE)

            for text in texts:
                for match in pattern.finditer(text):
                    start = max(0, match.start() - context_size)
                    end = min(len(text), match.end() + context_size)

                    left_context = text[start:match.start()].strip()
                    keyword = match.group()
                    right_context = text[match.end():end].strip()

                    concordances.append({
                        'left': left_context[-context_size:],
                        'keyword': keyword,
                        'right': right_context[:context_size]
                    })

                    if len(concordances) >= 100:  # Limit per term
                        break

                if len(concordances) >= 100:
                    break

            # Analyze collocates
            collocates = Counter()
            for conc in concordances:
                words = (conc['left'] + ' ' + conc['right']).lower().split()
                words = [w for w in words if w.isalpha() and len(w) > 2]
                collocates.update(words)

            # Remove the key term itself
            if term in collocates:
                del collocates[term]

            results[term] = {
                'total_occurrences': len(concordances),
                'sample_concordances': concordances[:20],
                'top_collocates': [
                    {'word': w, 'count': c}
                    for w, c in collocates.most_common(20)
                ]
            }

        return results

    def find_collocations(self, texts: List[str]) -> Dict:
        """Find significant collocations using NLTK."""
        if not HAS_NLTK:
            return {'error': 'nltk not installed'}

        # Combine all texts
        all_text = ' '.join(texts).lower()
        words = [w for w in word_tokenize(all_text) if w.isalpha() and len(w) > 2]

        # Remove stopwords
        try:
            from nltk.corpus import stopwords
            stop_words = set(stopwords.words('english'))
            words = [w for w in words if w not in stop_words]
        except Exception:
            pass

        # Find bigram collocations
        bigram_measures = BigramAssocMeasures()
        finder = BigramCollocationFinder.from_words(words)
        finder.apply_freq_filter(5)  # Minimum frequency

        # Get collocations by different measures
        pmi_collocations = finder.nbest(bigram_measures.pmi, 30)
        chi_collocations = finder.nbest(bigram_measures.chi_sq, 30)
        likelihood_collocations = finder.nbest(bigram_measures.likelihood_ratio, 30)

        return {
            'pmi_collocations': [' '.join(c) for c in pmi_collocations],
            'chi_square_collocations': [' '.join(c) for c in chi_collocations],
            'likelihood_ratio_collocations': [' '.join(c) for c in likelihood_collocations]
        }

    def get_word_vectors(self, words: List[str]) -> Optional[np.ndarray]:
        """Get word vectors for a list of words."""
        if 'word2vec' not in self.models:
            return None

        model = self.models['word2vec']
        vectors = []
        for word in words:
            if word in model.wv:
                vectors.append(model.wv[word])

        return np.array(vectors) if vectors else None

    def semantic_similarity(self, word1: str, word2: str) -> Optional[float]:
        """Calculate semantic similarity between two words."""
        if 'word2vec' not in self.models:
            return None

        model = self.models['word2vec']
        if word1 in model.wv and word2 in model.wv:
            return float(model.wv.similarity(word1, word2))
        return None

    def save_model(self, output_dir) -> bool:
        """
        Save trained models to disk.

        Args:
            output_dir: Path to output directory

        Returns:
            True if saved successfully, False otherwise
        """
        from pathlib import Path
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved = False

        if 'word2vec' in self.models:
            try:
                model_path = output_dir / 'word2vec.model'
                self.models['word2vec'].save(str(model_path))
                print(f"[NLP] Saved Word2Vec model to {model_path}")
                saved = True
            except Exception as e:
                print(f"[NLP] Error saving Word2Vec model: {e}")

        return saved


def run_nlp_analysis(df: pd.DataFrame, config: Optional[Dict] = None) -> Dict:
    """
    Convenience function to run NLP analysis.

    Args:
        df: DataFrame with abstracts
        config: Configuration dictionary

    Returns:
        Dictionary with NLP results
    """
    analyzer = NLPAnalyzer(df, config)
    return analyzer.run_all_analyses()
