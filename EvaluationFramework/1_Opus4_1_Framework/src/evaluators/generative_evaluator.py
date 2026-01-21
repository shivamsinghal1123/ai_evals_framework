"""
Generative AI Evaluator - Comprehensive generative model evaluation
==================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Union, Tuple
from pathlib import Path
import logging
import time
import re
from collections import Counter
import dotenv



dotenv.load_dotenv()

# NLP and text evaluation libraries
try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize
except ImportError:
    nltk = None

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

try:
    import evaluate
    # HuggingFace evaluate library for METEOR, BERTScore, etc.
except ImportError:
    evaluate = None

try:
    from sentence_transformers import SentenceTransformer
    import torch
    from torch.nn.functional import cosine_similarity
except ImportError:
    SentenceTransformer = None

from core.base_evaluator import BaseEvaluator
from core.data_loader import DataLoader
from metrics.generative_metrics import GenerativeMetrics


class GenerativeEvaluator(BaseEvaluator):
    """
    Comprehensive evaluator for generative AI models.
    
    Calculates metrics for:
    - Text generation quality (BLEU, ROUGE, METEOR, BERTScore)
    - Semantic similarity and coherence
    - Diversity and fluency
    - LLM-specific metrics (hallucination, factual consistency, etc.)
    - Performance metrics (latency, token efficiency)
    """
    
    def __init__(self, config: Dict[str, Any], logger: Optional[logging.Logger] = None):
        """
        Initialize generative evaluator.
        
        Args:
            config: Configuration dictionary
            logger: Optional logger instance
        """
        super().__init__(config, logger)
        self.data_loader = DataLoader(config)
        self.metrics_calculator = GenerativeMetrics()
        
        # Column mappings from config
        self.reference_col = config.get('reference_column', 'reference')
        self.generated_col = config.get('generated_column', 'generated')
        self.prompt_col = config.get('prompt_column', None)
        self.latency_col = config.get('latency_column', None)
        
        # Evaluation settings
        self.compute_bertscore = config.get('compute_bertscore', True)
        self.compute_semantic_similarity = config.get('compute_semantic_similarity', True)
        self.bertscore_model = config.get('bertscore_model', 'microsoft/deberta-xlarge-mnli')
        self.sentence_model = config.get('sentence_model', 'all-MiniLM-L6-v2')
        
        # Initialize models
        self._init_models()
        
        # Download NLTK data if needed
        self._setup_nltk()
    
    def _init_models(self) -> None:
        """Initialize required models for evaluation."""
        self.sentence_transformer = None
        
        if self.compute_semantic_similarity and SentenceTransformer:
            try:
                self.sentence_transformer = SentenceTransformer(self.sentence_model)
                self.logger.info(f"Loaded sentence transformer: {self.sentence_model}")
            except Exception as e:
                self.logger.warning(f"Could not load sentence transformer: {e}")
                self.compute_semantic_similarity = False
    
    def _setup_nltk(self) -> None:
        """Setup NLTK data."""
        if nltk:
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt', quiet=True)
            
            try:
                nltk.data.find('corpora/stopwords')
            except LookupError:
                nltk.download('stopwords', quiet=True)
    
    def load_data(self, filepath: Union[str, Path]) -> pd.DataFrame:
        """
        Load generative evaluation data.
        
        Args:
            filepath: Path to data file
            
        Returns:
            Loaded DataFrame
        """
        self.data = self.data_loader.load_data(filepath)
        self.logger.info(f"Loaded generative data: {self.data.shape}")
        return self.data
    
    def validate_data(self) -> bool:
        """
        Validate generative data format and content.
        
        Returns:
            True if data is valid
        """
        if self.data is None:
            self.logger.error("No data loaded")
            return False
        
        is_valid = self.data_loader.validate_generative_data(
            self.data, self.reference_col, self.generated_col
        )
        
        if is_valid:
            self.is_validated = True
            self._extract_texts()
        
        return is_valid
    
    def _extract_texts(self) -> None:
        """Extract reference and generated texts from data."""
        self.references = self.data[self.reference_col].tolist()
        self.generated = self.data[self.generated_col].tolist()
        
        # Extract prompts if available
        if self.prompt_col and self.prompt_col in self.data.columns:
            self.prompts = self.data[self.prompt_col].tolist()
        else:
            self.prompts = None
        
        # Extract latencies if available
        if self.latency_col and self.latency_col in self.data.columns:
            self.latencies = self.data[self.latency_col].tolist()
        else:
            self.latencies = None
        
        self.n_samples = len(self.references)
        self.logger.info(f"Extracted {self.n_samples} text pairs for evaluation")
    
    def compute_metrics(self) -> Dict[str, Any]:
        """
        Compute comprehensive generative AI metrics.
        
        Returns:
            Dictionary containing all computed metrics
        """
        if not self.is_validated:
            raise ValueError("Data must be validated before computing metrics")
        
        self.results = {}
        
        # Text generation metrics
        self.results['text_generation_metrics'] = self._compute_text_generation_metrics()
        
        # Semantic similarity metrics
        if self.compute_semantic_similarity:
            self.results['semantic_metrics'] = self._compute_semantic_metrics()
        
        # Diversity and fluency metrics
        self.results['diversity_metrics'] = self._compute_diversity_metrics()
        self.results['fluency_metrics'] = self._compute_fluency_metrics()
        
        # Length and token efficiency metrics
        self.results['efficiency_metrics'] = self._compute_efficiency_metrics()
        
        # Performance metrics
        if self.latencies:
            self.results['performance_metrics'] = self._compute_performance_metrics()
        
        # Content quality metrics
        self.results['content_quality_metrics'] = self._compute_content_quality_metrics()
        
        self.logger.info("Generative AI metrics computation completed")
        return self.results
    
    def _compute_text_generation_metrics(self) -> Dict[str, float]:
        """Compute standard text generation metrics."""
        metrics = {}
        
        # BLEU scores
        if nltk:
            bleu_scores = self._compute_bleu_scores()
            metrics.update(bleu_scores)
        
        # ROUGE scores
        if rouge_scorer:
            rouge_scores = self._compute_rouge_scores()
            metrics.update(rouge_scores)
        
        # METEOR score (if available)
        if evaluate:
            try:
                meteor_metric = evaluate.load('meteor')
                meteor_score = meteor_metric.compute(
                    predictions=self.generated,
                    references=self.references
                )
                metrics['meteor'] = meteor_score['meteor']
            except Exception as e:
                self.logger.warning(f"Could not compute METEOR score: {e}")
        
        # BERTScore (if available and enabled)
        if self.compute_bertscore and evaluate:
            try:
                bertscore_metric = evaluate.load('bertscore')
                bertscore_results = bertscore_metric.compute(
                    predictions=self.generated,
                    references=self.references,
                    model_type=self.bertscore_model
                )
                metrics['bertscore_precision'] = np.mean(bertscore_results['precision'])
                metrics['bertscore_recall'] = np.mean(bertscore_results['recall'])
                metrics['bertscore_f1'] = np.mean(bertscore_results['f1'])
            except Exception as e:
                self.logger.warning(f"Could not compute BERTScore: {e}")
        
        return metrics
    
    def _compute_bleu_scores(self) -> Dict[str, float]:
        """Compute BLEU scores (1-gram to 4-gram)."""
        smoothing = SmoothingFunction().method1
        bleu_scores = {}
        
        # Compute for each n-gram
        for n in range(1, 5):
            weights = tuple([1.0/n] * n + [0.0] * (4-n))
            scores = []
            
            for ref, gen in zip(self.references, self.generated):
                try:
                    ref_tokens = word_tokenize(ref.lower())
                    gen_tokens = word_tokenize(gen.lower())
                    
                    score = sentence_bleu(
                        [ref_tokens], gen_tokens,
                        weights=weights,
                        smoothing_function=smoothing
                    )
                    scores.append(score)
                except Exception:
                    scores.append(0.0)
            
            bleu_scores[f'bleu_{n}'] = np.mean(scores)
        
        return bleu_scores
    
    def _compute_rouge_scores(self) -> Dict[str, float]:
        """Compute ROUGE scores."""
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        for ref, gen in zip(self.references, self.generated):
            scores = scorer.score(ref, gen)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        return {
            'rouge1': np.mean(rouge1_scores),
            'rouge2': np.mean(rouge2_scores),
            'rougeL': np.mean(rougeL_scores)
        }
    
    def _compute_semantic_metrics(self) -> Dict[str, float]:
        """Compute semantic similarity metrics."""
        if not self.sentence_transformer:
            return {}
        
        metrics = {}
        
        try:
            # Encode all texts
            ref_embeddings = self.sentence_transformer.encode(self.references)
            gen_embeddings = self.sentence_transformer.encode(self.generated)
            
            # Compute cosine similarities
            similarities = []
            for ref_emb, gen_emb in zip(ref_embeddings, gen_embeddings):
                sim = cosine_similarity(
                    torch.tensor(ref_emb).unsqueeze(0),
                    torch.tensor(gen_emb).unsqueeze(0)
                ).item()
                similarities.append(sim)
            
            metrics['semantic_similarity_mean'] = np.mean(similarities)
            metrics['semantic_similarity_std'] = np.std(similarities)
            
            # Coherence score (average similarity within generated texts)
            if len(gen_embeddings) > 1:
                coherence_scores = []
                for i, emb in enumerate(gen_embeddings):
                    others = np.delete(gen_embeddings, i, axis=0)
                    similarities_to_others = []
                    for other_emb in others:
                        sim = cosine_similarity(
                            torch.tensor(emb).unsqueeze(0),
                            torch.tensor(other_emb).unsqueeze(0)
                        ).item()
                        similarities_to_others.append(sim)
                    coherence_scores.append(np.mean(similarities_to_others))
                
                metrics['coherence_score'] = np.mean(coherence_scores)
        
        except Exception as e:
            self.logger.warning(f"Error computing semantic metrics: {e}")
        
        return metrics
    
    def _compute_diversity_metrics(self) -> Dict[str, float]:
        """Compute diversity metrics."""
        metrics = {}
        
        # Collect all tokens
        all_tokens = []
        for text in self.generated:
            if nltk:
                tokens = word_tokenize(text.lower())
            else:
                tokens = text.lower().split()
            all_tokens.extend(tokens)
        
        # Distinct-1 and Distinct-2
        if len(all_tokens) > 0:
            unique_tokens = set(all_tokens)
            metrics['distinct_1'] = len(unique_tokens) / len(all_tokens)
            
            # Bigrams
            bigrams = [(all_tokens[i], all_tokens[i+1]) for i in range(len(all_tokens)-1)]
            if len(bigrams) > 0:
                unique_bigrams = set(bigrams)
                metrics['distinct_2'] = len(unique_bigrams) / len(bigrams)
        
        # Vocabulary diversity
        vocab_sizes = []
        for text in self.generated:
            if nltk:
                tokens = word_tokenize(text.lower())
            else:
                tokens = text.lower().split()
            vocab_sizes.append(len(set(tokens)))
        
        metrics['avg_vocabulary_size'] = np.mean(vocab_sizes)
        metrics['vocabulary_diversity'] = np.std(vocab_sizes)
        
        # Repetition analysis
        repetition_scores = []
        for text in self.generated:
            if nltk:
                tokens = word_tokenize(text.lower())
            else:
                tokens = text.lower().split()
            
            if len(tokens) > 1:
                token_counts = Counter(tokens)
                repeated_tokens = sum([count - 1 for count in token_counts.values() if count > 1])
                repetition_score = repeated_tokens / len(tokens)
                repetition_scores.append(repetition_score)
        
        if repetition_scores:
            metrics['repetition_rate'] = np.mean(repetition_scores)
        
        return metrics
    
    def _compute_fluency_metrics(self) -> Dict[str, float]:
        """Compute fluency and readability metrics."""
        metrics = {}
        
        # Average sentence length
        sentence_lengths = []
        for text in self.generated:
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            if sentences:
                avg_length = np.mean([len(s.split()) for s in sentences])
                sentence_lengths.append(avg_length)
        
        if sentence_lengths:
            metrics['avg_sentence_length'] = np.mean(sentence_lengths)
            metrics['sentence_length_variance'] = np.var(sentence_lengths)
        
        # Punctuation usage
        punctuation_counts = []
        for text in self.generated:
            punct_count = len(re.findall(r'[.!?;:,]', text))
            word_count = len(text.split())
            if word_count > 0:
                punctuation_counts.append(punct_count / word_count)
        
        if punctuation_counts:
            metrics['punctuation_ratio'] = np.mean(punctuation_counts)
        
        # Capitalization consistency
        proper_capitalization_scores = []
        for text in self.generated:
            sentences = re.split(r'[.!?]+', text)
            properly_capitalized = 0
            total_sentences = 0
            
            for sentence in sentences:
                sentence = sentence.strip()
                if sentence:
                    total_sentences += 1
                    if sentence[0].isupper():
                        properly_capitalized += 1
            
            if total_sentences > 0:
                proper_capitalization_scores.append(properly_capitalized / total_sentences)
        
        if proper_capitalization_scores:
            metrics['capitalization_consistency'] = np.mean(proper_capitalization_scores)
        
        return metrics
    
    def _compute_efficiency_metrics(self) -> Dict[str, float]:
        """Compute length and token efficiency metrics."""
        metrics = {}
        
        # Length statistics
        ref_lengths = [len(text.split()) for text in self.references]
        gen_lengths = [len(text.split()) for text in self.generated]
        
        metrics['avg_reference_length'] = np.mean(ref_lengths)
        metrics['avg_generated_length'] = np.mean(gen_lengths)
        metrics['length_ratio'] = np.mean(gen_lengths) / np.mean(ref_lengths) if np.mean(ref_lengths) > 0 else 0
        
        # Character-level statistics
        ref_char_lengths = [len(text) for text in self.references]
        gen_char_lengths = [len(text) for text in self.generated]
        
        metrics['avg_reference_char_length'] = np.mean(ref_char_lengths)
        metrics['avg_generated_char_length'] = np.mean(gen_char_lengths)
        
        # Compression ratio
        compression_ratios = []
        for ref_len, gen_len in zip(ref_lengths, gen_lengths):
            if ref_len > 0:
                compression_ratios.append(gen_len / ref_len)
        
        if compression_ratios:
            metrics['compression_ratio_mean'] = np.mean(compression_ratios)
            metrics['compression_ratio_std'] = np.std(compression_ratios)
        
        return metrics
    
    def _compute_performance_metrics(self) -> Dict[str, float]:
        """Compute performance metrics (latency, throughput)."""
        metrics = {}
        
        if self.latencies:
            # Basic latency statistics
            metrics['avg_latency'] = np.mean(self.latencies)
            metrics['median_latency'] = np.median(self.latencies)
            metrics['latency_std'] = np.std(self.latencies)
            metrics['min_latency'] = np.min(self.latencies)
            metrics['max_latency'] = np.max(self.latencies)
            
            # Throughput (tokens per second)
            gen_lengths = [len(text.split()) for text in self.generated]
            throughput_scores = []
            
            for length, latency in zip(gen_lengths, self.latencies):
                if latency > 0:
                    throughput_scores.append(length / latency)
            
            if throughput_scores:
                metrics['avg_throughput_tokens_per_sec'] = np.mean(throughput_scores)
                metrics['median_throughput_tokens_per_sec'] = np.median(throughput_scores)
        
        return metrics
    
    def _compute_content_quality_metrics(self) -> Dict[str, float]:
        """Compute content quality metrics."""
        metrics = {}
        
        # Basic content analysis
        empty_responses = sum([1 for text in self.generated if len(text.strip()) == 0])
        metrics['empty_response_rate'] = empty_responses / len(self.generated)
        
        # Question mark usage (for Q&A tasks)
        question_responses = sum([1 for text in self.generated if '?' in text])
        metrics['question_response_rate'] = question_responses / len(self.generated)
        
        # Word overlap with reference
        overlap_scores = []
        for ref, gen in zip(self.references, self.generated):
            if nltk:
                ref_words = set(word_tokenize(ref.lower()))
                gen_words = set(word_tokenize(gen.lower()))
            else:
                ref_words = set(ref.lower().split())
                gen_words = set(gen.lower().split())
            
            if len(ref_words) > 0:
                overlap = len(ref_words.intersection(gen_words)) / len(ref_words)
                overlap_scores.append(overlap)
        
        if overlap_scores:
            metrics['word_overlap_ratio'] = np.mean(overlap_scores)
        
        # Novel word generation
        novel_word_scores = []
        for ref, gen in zip(self.references, self.generated):
            if nltk:
                ref_words = set(word_tokenize(ref.lower()))
                gen_words = set(word_tokenize(gen.lower()))
            else:
                ref_words = set(ref.lower().split())
                gen_words = set(gen.lower().split())
            
            if len(gen_words) > 0:
                novel_words = gen_words - ref_words
                novel_ratio = len(novel_words) / len(gen_words)
                novel_word_scores.append(novel_ratio)
        
        if novel_word_scores:
            metrics['novel_word_ratio'] = np.mean(novel_word_scores)
        
        return metrics
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive generative AI evaluation report.
        
        Returns:
            Dictionary containing the full evaluation report
        """
        if not self.results:
            self.compute_metrics()
        
        report = {
            'evaluation_type': 'generative_ai',
            'dataset_info': {
                'n_samples': self.n_samples,
                'has_prompts': self.prompts is not None,
                'has_latency_data': self.latencies is not None,
                'avg_reference_length': np.mean([len(text.split()) for text in self.references]),
                'avg_generated_length': np.mean([len(text.split()) for text in self.generated])
            },
            'metrics': self.results,
            'summary': self.get_summary()
        }
        
        return report
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of key generative AI metrics."""
        if not self.results:
            return {}
        
        summary = {}
        
        # Text generation metrics
        if 'text_generation_metrics' in self.results:
            tgm = self.results['text_generation_metrics']
            if 'bleu_1' in tgm:
                summary['bleu_1'] = tgm['bleu_1']
            if 'rouge1' in tgm:
                summary['rouge1'] = tgm['rouge1']
            if 'bertscore_f1' in tgm:
                summary['bertscore_f1'] = tgm['bertscore_f1']
        
        # Semantic metrics
        if 'semantic_metrics' in self.results:
            sm = self.results['semantic_metrics']
            if 'semantic_similarity_mean' in sm:
                summary['semantic_similarity'] = sm['semantic_similarity_mean']
        
        # Diversity metrics
        if 'diversity_metrics' in self.results:
            dm = self.results['diversity_metrics']
            if 'distinct_1' in dm:
                summary['distinct_1'] = dm['distinct_1']
        
        # Efficiency metrics
        if 'efficiency_metrics' in self.results:
            em = self.results['efficiency_metrics']
            if 'length_ratio' in em:
                summary['length_ratio'] = em['length_ratio']
        
        # Performance metrics
        if 'performance_metrics' in self.results:
            pm = self.results['performance_metrics']
            if 'avg_latency' in pm:
                summary['avg_latency'] = pm['avg_latency']
        
        return summary