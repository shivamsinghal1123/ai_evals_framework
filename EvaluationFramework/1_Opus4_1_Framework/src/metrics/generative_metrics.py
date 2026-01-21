"""
Generative Metrics - Core generative AI metric calculations
==========================================================
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging
import re
from collections import Counter


class GenerativeMetrics:
    """
    Core generative AI metrics calculation class.
    
    Provides standardized methods for calculating various generative
    model metrics with proper error handling and validation.
    """
    
    def __init__(self):
        """Initialize generative metrics calculator."""
        self.logger = logging.getLogger(__name__)
    
    def calculate_bleu_score(self, reference: str, candidate: str, max_n: int = 4) -> Dict[str, float]:
        """
        Calculate BLEU scores for different n-grams.
        
        Args:
            reference: Reference text
            candidate: Generated text
            max_n: Maximum n-gram size
            
        Returns:
            Dictionary of BLEU scores
        """
        try:
            # Tokenize texts (simple whitespace tokenization)
            ref_tokens = reference.lower().split()
            cand_tokens = candidate.lower().split()
            
            bleu_scores = {}
            
            for n in range(1, max_n + 1):
                # Get n-grams
                ref_ngrams = self._get_ngrams(ref_tokens, n)
                cand_ngrams = self._get_ngrams(cand_tokens, n)
                
                if not cand_ngrams:
                    bleu_scores[f'bleu_{n}'] = 0.0
                    continue
                
                # Count matches
                matches = 0
                for ngram in cand_ngrams:
                    if ngram in ref_ngrams:
                        matches += min(cand_ngrams[ngram], ref_ngrams[ngram])
                
                # Calculate precision
                precision = matches / sum(cand_ngrams.values()) if sum(cand_ngrams.values()) > 0 else 0
                
                # Apply brevity penalty
                bp = self._brevity_penalty(len(ref_tokens), len(cand_tokens))
                
                # BLEU score with weights (uniform for simplicity)
                bleu_scores[f'bleu_{n}'] = bp * precision
            
            return bleu_scores
            
        except Exception as e:
            self.logger.error(f"Error calculating BLEU score: {e}")
            raise
    
    def calculate_rouge_score(self, reference: str, candidate: str) -> Dict[str, float]:
        """
        Calculate ROUGE scores (simplified implementation).
        
        Args:
            reference: Reference text
            candidate: Generated text
            
        Returns:
            Dictionary of ROUGE scores
        """
        try:
            ref_tokens = reference.lower().split()
            cand_tokens = candidate.lower().split()
            
            # ROUGE-1 (unigram overlap)
            ref_unigrams = Counter(ref_tokens)
            cand_unigrams = Counter(cand_tokens)
            
            rouge1 = self._calculate_f_measure(ref_unigrams, cand_unigrams)
            
            # ROUGE-2 (bigram overlap)
            ref_bigrams = Counter(self._get_ngrams_list(ref_tokens, 2))
            cand_bigrams = Counter(self._get_ngrams_list(cand_tokens, 2))
            
            rouge2 = self._calculate_f_measure(ref_bigrams, cand_bigrams)
            
            # ROUGE-L (Longest Common Subsequence)
            lcs_length = self._lcs_length(ref_tokens, cand_tokens)
            
            if len(ref_tokens) > 0 and len(cand_tokens) > 0:
                rouge_l_precision = lcs_length / len(cand_tokens)
                rouge_l_recall = lcs_length / len(ref_tokens)
                
                if rouge_l_precision + rouge_l_recall > 0:
                    rouge_l_f = 2 * rouge_l_precision * rouge_l_recall / (rouge_l_precision + rouge_l_recall)
                else:
                    rouge_l_f = 0.0
            else:
                rouge_l_f = 0.0
            
            return {
                'rouge_1': rouge1,
                'rouge_2': rouge2,
                'rouge_l': rouge_l_f
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating ROUGE score: {e}")
            raise
    
    def calculate_semantic_similarity(self, reference: str, candidate: str,
                                    embeddings_ref: Optional[np.ndarray] = None,
                                    embeddings_cand: Optional[np.ndarray] = None) -> float:
        """
        Calculate semantic similarity between texts.
        
        Args:
            reference: Reference text
            candidate: Generated text
            embeddings_ref: Pre-computed reference embeddings
            embeddings_cand: Pre-computed candidate embeddings
            
        Returns:
            Semantic similarity score
        """
        try:
            if embeddings_ref is not None and embeddings_cand is not None:
                # Use provided embeddings
                similarity = np.dot(embeddings_ref, embeddings_cand) / (
                    np.linalg.norm(embeddings_ref) * np.linalg.norm(embeddings_cand)
                )
                return float(similarity)
            else:
                # Fallback to simple word overlap similarity
                ref_words = set(reference.lower().split())
                cand_words = set(candidate.lower().split())
                
                if not ref_words and not cand_words:
                    return 1.0
                
                intersection = ref_words.intersection(cand_words)
                union = ref_words.union(cand_words)
                
                return len(intersection) / len(union) if union else 0.0
                
        except Exception as e:
            self.logger.error(f"Error calculating semantic similarity: {e}")
            raise
    
    def calculate_diversity_metrics(self, texts: List[str]) -> Dict[str, float]:
        """
        Calculate diversity metrics for a collection of generated texts.
        
        Args:
            texts: List of generated texts
            
        Returns:
            Dictionary of diversity metrics
        """
        try:
            if not texts:
                return {}
            
            # Collect all tokens
            all_tokens = []
            for text in texts:
                tokens = text.lower().split()
                all_tokens.extend(tokens)
            
            if not all_tokens:
                return {'distinct_1': 0.0, 'distinct_2': 0.0}
            
            # Distinct-1 (unique unigrams / total unigrams)
            unique_unigrams = len(set(all_tokens))
            distinct_1 = unique_unigrams / len(all_tokens)
            
            # Distinct-2 (unique bigrams / total bigrams)
            bigrams = []
            for i in range(len(all_tokens) - 1):
                bigrams.append((all_tokens[i], all_tokens[i + 1]))
            
            if bigrams:
                unique_bigrams = len(set(bigrams))
                distinct_2 = unique_bigrams / len(bigrams)
            else:
                distinct_2 = 0.0
            
            # Inter-text diversity (average pairwise distance)
            if len(texts) > 1:
                pairwise_distances = []
                for i in range(len(texts)):
                    for j in range(i + 1, len(texts)):
                        # Simple Jaccard distance
                        words_i = set(texts[i].lower().split())
                        words_j = set(texts[j].lower().split())
                        
                        if not words_i and not words_j:
                            distance = 0.0
                        else:
                            intersection = words_i.intersection(words_j)
                            union = words_i.union(words_j)
                            distance = 1 - (len(intersection) / len(union)) if union else 0.0
                        
                        pairwise_distances.append(distance)
                
                inter_text_diversity = np.mean(pairwise_distances)
            else:
                inter_text_diversity = 0.0
            
            return {
                'distinct_1': distinct_1,
                'distinct_2': distinct_2,
                'inter_text_diversity': inter_text_diversity,
                'vocabulary_size': unique_unigrams
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating diversity metrics: {e}")
            raise
    
    def calculate_fluency_metrics(self, text: str) -> Dict[str, float]:
        """
        Calculate fluency metrics for generated text.
        
        Args:
            text: Generated text
            
        Returns:
            Dictionary of fluency metrics
        """
        try:
            # Sentence segmentation (simple approach)
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if not sentences:
                return {
                    'avg_sentence_length': 0.0,
                    'sentence_count': 0,
                    'word_count': 0,
                    'punctuation_ratio': 0.0
                }
            
            # Average sentence length
            sentence_lengths = [len(sentence.split()) for sentence in sentences]
            avg_sentence_length = np.mean(sentence_lengths)
            
            # Word count
            word_count = len(text.split())
            
            # Punctuation ratio
            punctuation_count = len(re.findall(r'[.!?;:,]', text))
            punctuation_ratio = punctuation_count / word_count if word_count > 0 else 0
            
            # Capitalization consistency
            properly_capitalized = 0
            for sentence in sentences:
                if sentence and sentence[0].isupper():
                    properly_capitalized += 1
            
            capitalization_consistency = properly_capitalized / len(sentences) if sentences else 0
            
            return {
                'avg_sentence_length': avg_sentence_length,
                'sentence_count': len(sentences),
                'word_count': word_count,
                'punctuation_ratio': punctuation_ratio,
                'capitalization_consistency': capitalization_consistency
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating fluency metrics: {e}")
            raise
    
    def calculate_repetition_metrics(self, text: str) -> Dict[str, float]:
        """
        Calculate repetition and redundancy metrics.
        
        Args:
            text: Generated text
            
        Returns:
            Dictionary of repetition metrics
        """
        try:
            words = text.lower().split()
            
            if not words:
                return {
                    'repetition_rate': 0.0,
                    'unique_word_ratio': 0.0,
                    'max_repeated_ngram_length': 0
                }
            
            # Word-level repetition
            word_counts = Counter(words)
            repeated_words = sum(count - 1 for count in word_counts.values() if count > 1)
            repetition_rate = repeated_words / len(words)
            
            # Unique word ratio
            unique_words = len(set(words))
            unique_word_ratio = unique_words / len(words)
            
            # Find longest repeated n-gram
            max_repeated_length = 0
            for n in range(2, min(10, len(words) // 2 + 1)):
                ngrams = self._get_ngrams_list(words, n)
                ngram_counts = Counter(ngrams)
                
                for ngram, count in ngram_counts.items():
                    if count > 1:
                        max_repeated_length = max(max_repeated_length, n)
                        break
            
            return {
                'repetition_rate': repetition_rate,
                'unique_word_ratio': unique_word_ratio,
                'max_repeated_ngram_length': max_repeated_length
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating repetition metrics: {e}")
            raise
    
    def calculate_length_metrics(self, reference: str, candidate: str) -> Dict[str, Union[int, float]]:
        """
        Calculate length-related metrics.
        
        Args:
            reference: Reference text
            candidate: Generated text
            
        Returns:
            Dictionary of length metrics
        """
        try:
            ref_words = reference.split()
            cand_words = candidate.split()
            
            ref_chars = len(reference)
            cand_chars = len(candidate)
            
            return {
                'reference_word_count': len(ref_words),
                'candidate_word_count': len(cand_words),
                'reference_char_count': ref_chars,
                'candidate_char_count': cand_chars,
                'length_ratio_words': len(cand_words) / len(ref_words) if ref_words else 0,
                'length_ratio_chars': cand_chars / ref_chars if ref_chars > 0 else 0,
                'length_difference_words': len(cand_words) - len(ref_words),
                'length_difference_chars': cand_chars - ref_chars
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating length metrics: {e}")
            raise
    
    def _get_ngrams(self, tokens: List[str], n: int) -> Counter:
        """Get n-grams as Counter object."""
        ngrams = Counter()
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i + n])
            ngrams[ngram] += 1
        return ngrams
    
    def _get_ngrams_list(self, tokens: List[str], n: int) -> List[Tuple]:
        """Get n-grams as list of tuples."""
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngrams.append(tuple(tokens[i:i + n]))
        return ngrams
    
    def _brevity_penalty(self, ref_len: int, cand_len: int) -> float:
        """Calculate BLEU brevity penalty."""
        if cand_len > ref_len:
            return 1.0
        elif cand_len == 0:
            return 0.0
        else:
            return np.exp(1 - ref_len / cand_len)
    
    def _calculate_f_measure(self, ref_counts: Counter, cand_counts: Counter) -> float:
        """Calculate F-measure from token counts."""
        overlap = 0
        for token in cand_counts:
            if token in ref_counts:
                overlap += min(cand_counts[token], ref_counts[token])
        
        precision = overlap / sum(cand_counts.values()) if sum(cand_counts.values()) > 0 else 0
        recall = overlap / sum(ref_counts.values()) if sum(ref_counts.values()) > 0 else 0
        
        if precision + recall > 0:
            return 2 * precision * recall / (precision + recall)
        else:
            return 0.0
    
    def _lcs_length(self, seq1: List[str], seq2: List[str]) -> int:
        """Calculate Longest Common Subsequence length."""
        m, n = len(seq1), len(seq2)
        
        # Create LCS table
        lcs_table = [[0] * (n + 1) for _ in range(m + 1)]
        
        # Fill the table
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i - 1] == seq2[j - 1]:
                    lcs_table[i][j] = lcs_table[i - 1][j - 1] + 1
                else:
                    lcs_table[i][j] = max(lcs_table[i - 1][j], lcs_table[i][j - 1])
        
        return lcs_table[m][n]
    
    def validate_inputs(self, reference: str, candidate: str) -> bool:
        """
        Validate input texts for metric calculation.
        
        Args:
            reference: Reference text
            candidate: Generated text
            
        Returns:
            True if inputs are valid
        """
        try:
            if reference is None or candidate is None:
                raise ValueError("Reference and candidate texts cannot be None")
            
            if not isinstance(reference, str) or not isinstance(candidate, str):
                raise ValueError("Reference and candidate must be strings")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Input validation failed: {e}")
            return False