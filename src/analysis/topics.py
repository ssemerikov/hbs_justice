"""
Topic Modeling Module

Implements LDA with coherence optimization and BERTopic for neural topic modeling.
Includes dynamic topic modeling for temporal analysis.
"""

import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm

# Gensim imports
try:
    from gensim import corpora
    from gensim.models import LdaMulticore, CoherenceModel
    from gensim.models.phrases import Phrases, Phraser
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False

# BERTopic imports
try:
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    HAS_BERTOPIC = True
except ImportError:
    HAS_BERTOPIC = False

# NLTK imports
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    HAS_NLTK = True
except ImportError:
    HAS_NLTK = False


class TopicModeler:
    """Topic modeling with LDA and BERTopic."""

    def __init__(self, df: pd.DataFrame, config: Optional[Dict] = None):
        """
        Initialize topic modeler.

        Args:
            df: DataFrame with 'abstract_cleaned' column
            config: Configuration dictionary
        """
        self.df = df
        self.config = config or {}
        self.results = {}
        self.models = {}

        # Ensure NLTK data is downloaded
        if HAS_NLTK:
            self._ensure_nltk_data()

    def _ensure_nltk_data(self):
        """Download required NLTK data."""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
        try:
            nltk.data.find('taggers/averaged_perceptron_tagger')
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)

    def run_all_analyses(self) -> Dict:
        """Run all topic modeling analyses."""
        # Get abstracts
        if 'abstract_cleaned' in self.df.columns:
            abstracts = self.df['abstract_cleaned'].dropna().tolist()
        elif 'abstract' in self.df.columns:
            abstracts = self.df['abstract'].dropna().tolist()
        else:
            return {'error': 'No abstract column found'}

        if len(abstracts) < 10:
            return {'error': 'Too few abstracts for topic modeling'}

        print(f"Running topic modeling on {len(abstracts)} abstracts...")

        # Preprocess texts
        print("Preprocessing texts...")
        processed_texts = self._preprocess_texts(abstracts)

        # Run LDA with optimization
        if HAS_GENSIM:
            print("Running LDA with coherence optimization...")
            self.results['lda'] = self.run_lda_optimized(processed_texts)
        else:
            self.results['lda'] = {'error': 'gensim not installed'}

        # Run BERTopic
        if HAS_BERTOPIC:
            print("Running BERTopic...")
            self.results['bertopic'] = self.run_bertopic(abstracts)
        else:
            self.results['bertopic'] = {'error': 'bertopic not installed'}

        # Dynamic topic analysis
        if HAS_GENSIM and 'pub_year' in self.df.columns:
            print("Running dynamic topic analysis...")
            self.results['dynamic_topics'] = self.dynamic_topic_analysis()

        return self.results

    def _preprocess_texts(self, texts: List[str]) -> List[List[str]]:
        """Preprocess texts for LDA."""
        if not HAS_NLTK:
            # Basic preprocessing without NLTK
            processed = []
            for text in texts:
                tokens = text.lower().split()
                tokens = [t for t in tokens if len(t) > 2 and t.isalpha()]
                processed.append(tokens)
            return processed

        stop_words = set(stopwords.words('english'))
        # Add domain-specific stopwords
        stop_words.update([
            'study', 'research', 'paper', 'article', 'findings', 'results',
            'analysis', 'data', 'method', 'approach', 'using', 'used',
            'based', 'also', 'however', 'therefore', 'thus', 'may', 'might',
            'would', 'could', 'one', 'two', 'three', 'first', 'second',
            'show', 'shows', 'shown', 'find', 'found', 'suggest', 'suggests'
        ])

        lemmatizer = WordNetLemmatizer()

        processed = []
        for text in tqdm(texts, desc="Preprocessing"):
            # Tokenize
            tokens = word_tokenize(text.lower())

            # Remove punctuation and numbers
            tokens = [t for t in tokens if t.isalpha() and len(t) > 2]

            # Remove stopwords
            tokens = [t for t in tokens if t not in stop_words]

            # Lemmatize
            tokens = [lemmatizer.lemmatize(t) for t in tokens]

            processed.append(tokens)

        # Detect bigrams and trigrams
        if len(processed) > 100:
            bigram = Phrases(processed, min_count=5, threshold=10)
            trigram = Phrases(bigram[processed], min_count=3, threshold=10)

            bigram_mod = Phraser(bigram)
            trigram_mod = Phraser(trigram)

            processed = [trigram_mod[bigram_mod[doc]] for doc in processed]

        return processed

    def run_lda_optimized(self, processed_texts: List[List[str]]) -> Dict:
        """Run LDA with coherence optimization."""
        if not HAS_GENSIM:
            return {'error': 'gensim not installed'}

        # Create dictionary and corpus
        dictionary = corpora.Dictionary(processed_texts)

        # Filter extremes
        dictionary.filter_extremes(no_below=5, no_above=0.5)

        corpus = [dictionary.doc2bow(text) for text in processed_texts]

        if len(dictionary) < 10:
            return {'error': 'Dictionary too small after filtering'}

        # Optimize number of topics
        k_range = range(
            self.config.get('lda_min_topics', 5),
            self.config.get('lda_max_topics', 20)
        )

        coherence_scores = []
        models = {}

        print(f"Testing topic counts: {list(k_range)}")

        for k in tqdm(k_range, desc="Optimizing topics"):
            model = LdaMulticore(
                corpus=corpus,
                id2word=dictionary,
                num_topics=k,
                random_state=self.config.get('random_seed', 42),
                chunksize=100,
                passes=10,
                per_word_topics=True,
                workers=2
            )

            coherence_model = CoherenceModel(
                model=model,
                texts=processed_texts,
                dictionary=dictionary,
                coherence='c_v'
            )

            coherence = coherence_model.get_coherence()
            coherence_scores.append({'k': k, 'coherence': coherence})
            models[k] = model

        # Find optimal k
        best_result = max(coherence_scores, key=lambda x: x['coherence'])
        optimal_k = best_result['k']
        best_model = models[optimal_k]

        self.models['lda'] = best_model
        self.models['lda_dictionary'] = dictionary
        self.models['lda_corpus'] = corpus

        # Get topics
        topics = []
        for idx in range(optimal_k):
            topic_words = best_model.show_topic(idx, topn=15)
            topics.append({
                'topic_id': idx,
                'words': [{'word': w, 'weight': round(p, 4)} for w, p in topic_words],
                'top_words': [w for w, p in topic_words[:10]]
            })

        # Get document-topic distribution
        doc_topics = []
        for doc_bow in corpus:
            topic_dist = best_model.get_document_topics(doc_bow)
            doc_topics.append(dict(topic_dist))

        # Topic prevalence
        topic_prevalence = defaultdict(float)
        for dt in doc_topics:
            for topic_id, prob in dt.items():
                topic_prevalence[topic_id] += prob

        total_docs = len(doc_topics)
        topic_prevalence = {
            k: round(v / total_docs * 100, 2)
            for k, v in topic_prevalence.items()
        }

        return {
            'optimal_k': optimal_k,
            'coherence_scores': coherence_scores,
            'best_coherence': round(best_result['coherence'], 4),
            'topics': topics,
            'topic_prevalence': topic_prevalence,
            'num_documents': len(corpus),
            'vocabulary_size': len(dictionary)
        }

    def run_bertopic(self, texts: List[str]) -> Dict:
        """Run BERTopic for neural topic modeling."""
        if not HAS_BERTOPIC:
            return {'error': 'bertopic not installed'}

        try:
            # Initialize BERTopic
            topic_model = BERTopic(
                embedding_model='all-MiniLM-L6-v2',
                nr_topics='auto',
                top_n_words=10,
                verbose=True,
                calculate_probabilities=True
            )

            # Fit model
            topics, probs = topic_model.fit_transform(texts)

            self.models['bertopic'] = topic_model

            # Get topic info
            topic_info = topic_model.get_topic_info()

            # Format results
            topics_data = []
            for topic_id in topic_info['Topic'].unique():
                if topic_id == -1:  # Skip outlier topic
                    continue
                topic_words = topic_model.get_topic(topic_id)
                if topic_words:
                    topics_data.append({
                        'topic_id': topic_id,
                        'words': [{'word': w, 'weight': round(s, 4)} for w, s in topic_words[:15]],
                        'top_words': [w for w, s in topic_words[:10]],
                        'count': int(topic_info[topic_info['Topic'] == topic_id]['Count'].values[0])
                    })

            # Topic distribution
            topic_counts = pd.Series(topics).value_counts()
            topic_distribution = {
                int(k): int(v) for k, v in topic_counts.items()
                if k != -1
            }

            return {
                'num_topics': len(topics_data),
                'topics': topics_data,
                'topic_distribution': topic_distribution,
                'outlier_count': int((pd.Series(topics) == -1).sum()),
                'num_documents': len(texts)
            }

        except Exception as e:
            return {'error': str(e)}

    def dynamic_topic_analysis(self) -> Dict:
        """Analyze topic evolution over time periods."""
        if 'lda' not in self.models:
            return {'error': 'LDA model not trained'}

        model = self.models['lda']
        corpus = self.models['lda_corpus']

        # Get time periods
        if 'time_period' not in self.df.columns:
            return {'error': 'No time_period column'}

        # Filter to documents with abstracts and periods
        df_filtered = self.df[
            (self.df['abstract_cleaned'].notna()) |
            (self.df['abstract'].notna())
        ].copy()

        if len(df_filtered) != len(corpus):
            return {'error': 'Mismatch between corpus and dataframe'}

        # Get topic distribution per period
        period_topics = defaultdict(lambda: defaultdict(float))
        period_counts = defaultdict(int)

        for idx, (doc_bow, (_, row)) in enumerate(zip(corpus, df_filtered.iterrows())):
            period = row.get('time_period')
            if not period:
                continue

            topic_dist = model.get_document_topics(doc_bow)
            period_counts[period] += 1

            for topic_id, prob in topic_dist:
                period_topics[period][topic_id] += prob

        # Normalize by period
        evolution = {}
        for period in ['early', 'middle', 'recent']:
            if period in period_topics:
                total = period_counts[period]
                evolution[period] = {
                    f'topic_{k}': round(v / total * 100, 2)
                    for k, v in period_topics[period].items()
                }

        # Calculate trend (emerging vs declining)
        trends = {}
        num_topics = model.num_topics
        for topic_id in range(num_topics):
            early = evolution.get('early', {}).get(f'topic_{topic_id}', 0)
            recent = evolution.get('recent', {}).get(f'topic_{topic_id}', 0)

            if early > 0:
                change = ((recent - early) / early) * 100
            else:
                change = 100 if recent > 0 else 0

            trends[f'topic_{topic_id}'] = {
                'early': early,
                'recent': recent,
                'change_percent': round(change, 1),
                'trend': 'emerging' if change > 20 else ('declining' if change < -20 else 'stable')
            }

        return {
            'period_distribution': evolution,
            'period_counts': dict(period_counts),
            'trends': trends
        }

    def generate_pyldavis_html(self, output_path: str) -> bool:
        """Generate pyLDAvis visualization."""
        if 'lda' not in self.models:
            return False

        try:
            import pyLDAvis
            import pyLDAvis.gensim_models

            model = self.models['lda']
            corpus = self.models['lda_corpus']
            dictionary = self.models['lda_dictionary']

            vis_data = pyLDAvis.gensim_models.prepare(
                model, corpus, dictionary
            )

            pyLDAvis.save_html(vis_data, output_path)
            return True

        except Exception as e:
            print(f"Error generating pyLDAvis: {e}")
            return False

    def get_topic_labels(self) -> Dict[int, str]:
        """Generate descriptive labels for topics based on top words."""
        if 'lda' not in self.results:
            return {}

        labels = {}
        for topic in self.results['lda'].get('topics', []):
            topic_id = topic['topic_id']
            top_words = topic['top_words'][:3]
            labels[topic_id] = ' / '.join(top_words).title()

        return labels

    def assign_documents_to_topics(self) -> pd.DataFrame:
        """Assign dominant topic to each document."""
        if 'lda' not in self.models:
            return pd.DataFrame()

        model = self.models['lda']
        corpus = self.models['lda_corpus']

        assignments = []
        for idx, doc_bow in enumerate(corpus):
            topic_dist = model.get_document_topics(doc_bow)
            if topic_dist:
                dominant = max(topic_dist, key=lambda x: x[1])
                assignments.append({
                    'doc_idx': idx,
                    'dominant_topic': dominant[0],
                    'topic_probability': round(dominant[1], 4)
                })

        return pd.DataFrame(assignments)

    def save_model(self, output_dir) -> bool:
        """
        Save trained LDA model, dictionary, and corpus to disk.

        Args:
            output_dir: Path to output directory

        Returns:
            True if saved successfully, False otherwise
        """
        from pathlib import Path
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved = False

        if 'lda' in self.models:
            try:
                # Save LDA model
                model_path = output_dir / 'lda.model'
                self.models['lda'].save(str(model_path))
                print(f"[Topics] Saved LDA model to {model_path}")
                saved = True

                # Save dictionary
                if 'lda_dictionary' in self.models:
                    dict_path = output_dir / 'dictionary.dict'
                    self.models['lda_dictionary'].save(str(dict_path))
                    print(f"[Topics] Saved dictionary to {dict_path}")

                # Save corpus
                if 'lda_corpus' in self.models:
                    from gensim.corpora import MmCorpus
                    corpus_path = output_dir / 'corpus.mm'
                    MmCorpus.serialize(str(corpus_path), self.models['lda_corpus'])
                    print(f"[Topics] Saved corpus to {corpus_path}")

            except Exception as e:
                print(f"[Topics] Error saving LDA model: {e}")

        return saved


def run_topic_modeling(df: pd.DataFrame, config: Optional[Dict] = None) -> Dict:
    """
    Convenience function to run topic modeling.

    Args:
        df: DataFrame with abstracts
        config: Configuration dictionary

    Returns:
        Dictionary with topic modeling results
    """
    modeler = TopicModeler(df, config)
    return modeler.run_all_analyses()
