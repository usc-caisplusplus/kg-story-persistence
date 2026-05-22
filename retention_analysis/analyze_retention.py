"""
NER-Based Story Retention Analysis

Analyzes character and relationship retention rates by extracting entities
directly from story chapter text files using NLP (spaCy)
"""

import os
import re
from pathlib import Path
from typing import Dict, List, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict, Counter
import csv
import spacy
from difflib import SequenceMatcher


@dataclass
class Character:
    """Represents a character extracted from text."""
    name: str
    canonical_name: str  # Normalized version for matching

    def __hash__(self):
        return hash(self.canonical_name)

    def __eq__(self, other):
        return isinstance(other, Character) and self.canonical_name == other.canonical_name


@dataclass
class Relationship:
    """Represents a relationship between characters."""
    source: str
    target: str
    rel_type: str
    frequency: int = 1

    def __hash__(self):
        pair = tuple(sorted([self.source, self.target]))
        return hash(pair)

    def __eq__(self, other):
        if not isinstance(other, Relationship):
            return False
        self_pair = tuple(sorted([self.source, self.target]))
        other_pair = tuple(sorted([other.source, other.target]))
        return self_pair == other_pair


class CharacterNameNormalizer:
    """Normalizes character names for consistent matching."""

    @staticmethod
    def normalize(name: str) -> str:
        """
        Normalize a character name for matching.
        """
        # Remove possessives
        name = re.sub(r"'s\b", "", name)

        # Remove common titles
        titles = ['Detective', 'Officer', 'Dr.', 'Mr.', 'Mrs.', 'Ms.', 'Miss']
        for title in titles:
            name = re.sub(rf'\b{title}\b', '', name, flags=re.IGNORECASE)

        # Remove extra whitespace
        name = ' '.join(name.split())

        return name.strip()

    @staticmethod
    def are_similar(name1: str, name2: str, threshold: float = 0.7) -> bool:
        """Check if two names are similar enough to be the same character."""
        # Exact match
        if name1 == name2:
            return True

        # Check if one is substring of the other
        if name1 in name2 or name2 in name1:
            return True

        # Fuzzy string matching
        ratio = SequenceMatcher(None, name1.lower(), name2.lower()).ratio()
        return ratio >= threshold

    @staticmethod
    def get_canonical_name(name: str, existing_names: Set[str]) -> str:
        """
        Get canonical name by matching against existing names.
        """
        normalized = CharacterNameNormalizer.normalize(name)

        for existing in existing_names:
            if CharacterNameNormalizer.are_similar(normalized, existing):
                return existing

        return normalized


class TextBasedExtractor:
    """Extracts characters and relationships from text using NLP."""

    def __init__(self, use_gpu: bool = True):

        # Enable GPU if available
        if use_gpu:
            try:
                spacy.prefer_gpu()
                print("  GPU acceleration enabled for spaCy")
            except Exception as e:
                print(f"  GPU not available, using CPU: {e}")

        self.nlp = spacy.load("en_core_web_sm")

        # Disable unnecessary pipeline components for speed
        # Keep only: tok2vec, ner (we need NER and dependencies)
        disable = []
        for pipe_name in self.nlp.pipe_names:
            if pipe_name not in ['tok2vec', 'tagger', 'parser', 'ner']:
                disable.append(pipe_name)

        if disable:
            print(f"  Disabled pipeline components: {', '.join(disable)}")
            for pipe_name in disable:
                self.nlp.disable_pipe(pipe_name)

        self.normalizer = CharacterNameNormalizer()

    def extract_characters(self, text: str, existing_chars: Set[str]) -> Set[Character]:
        """
        Extract character names from text using NER.
        """
        doc = self.nlp(text)
        characters = set()

        for ent in doc.ents:
            if ent.label_ == "PERSON":
                canonical = self.normalizer.get_canonical_name(ent.text, existing_chars)
                characters.add(Character(name=ent.text, canonical_name=canonical))
                existing_chars.add(canonical)

        return characters

    def extract_cooccurrence_relationships(
        self,
        text: str,
        characters: Set[Character],
        window_size: int = 5
    ) -> Set[Relationship]:
        """
        Extract relationships based on character co-occurrence in text.
        """
        doc = self.nlp(text)
        relationships = []

        # Get character canonical names for matching
        char_names = {c.canonical_name for c in characters}

        # Organize entities by sentence
        sentences = list(doc.sents)

        for i, sent in enumerate(sentences):
            # Get characters in current sentence and surrounding window
            window_start = max(0, i - window_size // 2)
            window_end = min(len(sentences), i + window_size // 2 + 1)

            window_chars = set()
            for s in sentences[window_start:window_end]:
                for ent in s.ents:
                    if ent.label_ == "PERSON":
                        canonical = self.normalizer.normalize(ent.text)
                        if canonical in char_names:
                            window_chars.add(canonical)

            # Create relationships between characters in the window
            window_chars = list(window_chars)
            for j in range(len(window_chars)):
                for k in range(j + 1, len(window_chars)):
                    relationships.append(Relationship(
                        source=window_chars[j],
                        target=window_chars[k],
                        rel_type="co-occurrence"
                    ))

        # Aggregate relationships and count frequency
        rel_counter = Counter(relationships)
        return {Relationship(r.source, r.target, r.rel_type, count)
                for r, count in rel_counter.items()}

    def extract_dependency_relationships(
        self,
        text: str,
        characters: Set[Character]
    ) -> Set[Relationship]:
        """
        Extract relationships using dependency parsing.
        """
        doc = self.nlp(text)
        relationships = []
        char_names = {c.canonical_name for c in characters}

        # Map tokens to character names
        token_to_char = {}
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                canonical = self.normalizer.normalize(ent.text)
                if canonical in char_names:
                    for token in ent:
                        token_to_char[token.i] = canonical

        # Find verb-based relationships
        for token in doc:
            if token.pos_ == "VERB":
                # Find subject and object
                subj = None
                obj = None

                for child in token.children:
                    if child.dep_ in ["nsubj", "nsubjpass"]:
                        if child.i in token_to_char:
                            subj = token_to_char[child.i]
                    elif child.dep_ in ["dobj", "pobj", "dative"]:
                        if child.i in token_to_char:
                            obj = token_to_char[child.i]

                # Create relationship if both subject and object found
                if subj and obj and subj != obj:
                    relationships.append(Relationship(
                        source=subj,
                        target=obj,
                        rel_type=f"verb:{token.lemma_}"
                    ))

        # Aggregate relationships
        rel_counter = Counter(relationships)
        return {Relationship(r.source, r.target, r.rel_type, count)
                for r, count in rel_counter.items()}


class TextBasedRetentionAnalyzer:

    def __init__(self, stories_base_path: str):
        self.stories_base_path = Path(stories_base_path)
        self.extractor = TextBasedExtractor()

    def get_story_directories(self) -> List[str]:
        """Get all story directories."""
        if not self.stories_base_path.exists():
            return []

        return sorted([
            d.name for d in self.stories_base_path.iterdir()
            if d.is_dir() and d.name.startswith('story')
        ])

    def get_chapter_count(self, story_dir: str) -> int:
        """Get number of chapters in a story."""
        story_path = self.stories_base_path / story_dir
        chapter_files = list(story_path.glob('chapter_*.txt'))

        if not chapter_files:
            return 0

        chapter_nums = []
        for f in chapter_files:
            match = re.search(r'chapter_(\d+)\.txt', f.name)
            if match:
                chapter_nums.append(int(match.group(1)))

        return max(chapter_nums) if chapter_nums else 0

    def analyze_story(self, story_dir: str) -> Dict:
        """
        Analyze retention metrics for a single story.
        """
        story_path = self.stories_base_path / story_dir
        num_chapters = self.get_chapter_count(story_dir)

        if num_chapters == 0:
            return None

        print(f"    Analyzing {story_dir} ({num_chapters} chapters)...")

        # Load all chapter texts first
        chapter_texts = []
        chapter_nums = []

        for i in range(1, num_chapters + 1):
            chapter_file = story_path / f'chapter_{i}.txt'
            if not chapter_file.exists():
                continue
            text = chapter_file.read_text(encoding='utf-8', errors='ignore')
            chapter_texts.append(text)
            chapter_nums.append(i)

        if not chapter_texts:
            return None

        # Process all chapters in batch for speed (GPU acceleration benefits from batching)
        print(f"      Processing {len(chapter_texts)} chapters in batch...")
        docs = list(self.extractor.nlp.pipe(chapter_texts, batch_size=8))

        # Extract characters and relationships from each chapter
        chapters = {}
        all_canonical_names = set()

        for i, (chapter_num, doc) in enumerate(zip(chapter_nums, docs)):
            # Extract characters from processed doc
            characters = set()
            for ent in doc.ents:
                if ent.label_ == "PERSON":
                    canonical = self.extractor.normalizer.get_canonical_name(
                        ent.text, all_canonical_names
                    )
                    characters.add(Character(name=ent.text, canonical_name=canonical))
                    all_canonical_names.add(canonical)

            # Extract relationships using the already-processed doc
            cooccurrence_rels = self._extract_cooccurrence_from_doc(
                doc, characters, window_size=5
            )
            dependency_rels = self._extract_dependency_from_doc(doc, characters)

            # Combine relationships
            all_rels = cooccurrence_rels | dependency_rels

            chapters[chapter_num] = {
                'characters': {c.canonical_name for c in characters},
                'relationships': all_rels
            }

        # Calculate retention metrics
        metrics = {
            'story': story_dir,
            'num_chapters': num_chapters,
            'chapters': []
        }

        all_characters_ever = set()
        all_relationships_ever = set()

        for chapter_num in range(1, num_chapters + 1):
            if chapter_num not in chapters:
                continue

            chapter_data = self._analyze_chapter(
                chapter_num, chapters, all_characters_ever, all_relationships_ever
            )
            metrics['chapters'].append(chapter_data)

            # Update cumulative sets
            all_characters_ever.update(chapters[chapter_num]['characters'])
            all_relationships_ever.update(chapters[chapter_num]['relationships'])

        return metrics

    def _analyze_chapter(
        self,
        chapter: int,
        chapters: Dict,
        all_characters_ever: Set[str],
        all_relationships_ever: Set[Relationship]
    ) -> Dict:
        """Analyze metrics for a single chapter."""
        current_chars = chapters[chapter]['characters']
        current_rels = chapters[chapter]['relationships']

        metrics = {
            'chapter': chapter,
            'total_characters': len(current_chars),
            'total_relationships': len(current_rels),
            'new_characters': 0,
            'new_relationships': 0,
        }

        # Calculate new introductions (never seen before across all previous chapters)
        metrics['new_characters'] = len(current_chars - all_characters_ever)
        metrics['new_relationships'] = len(current_rels - all_relationships_ever)

        # Chapter 1 baseline retention
        # Note: Chapter 1 should be excluded from retention analysis entirely
        # For chapters 2+, set to None if chapter 1 had 0 entities (undefined)
        if chapter > 1 and 1 in chapters:
            ch1_chars = chapters[1]['characters']
            ch1_rels = chapters[1]['relationships']

            if len(ch1_chars) > 0:
                retained = len(current_chars & ch1_chars)
                metrics['ch1_character_retention'] = retained / len(ch1_chars)
            else:
                # Division by zero - retention is undefined, not 0
                metrics['ch1_character_retention'] = None

            if len(ch1_rels) > 0:
                retained = len(current_rels & ch1_rels)
                metrics['ch1_relationship_retention'] = retained / len(ch1_rels)
            else:
                # Division by zero - retention is undefined, not 0
                metrics['ch1_relationship_retention'] = None
        else:
            # Chapter 1 has no baseline to compare against - undefined
            metrics['ch1_character_retention'] = None
            metrics['ch1_relationship_retention'] = None

        # Rolling window retention
        # Note: Chapter 1 has no previous chapter, set to None (undefined)
        # For chapters 2+, set to None if previous chapter had 0 entities (undefined)
        if chapter > 1 and (chapter - 1) in chapters:
            prev_chars = chapters[chapter - 1]['characters']
            prev_rels = chapters[chapter - 1]['relationships']

            if len(prev_chars) > 0:
                retained = len(current_chars & prev_chars)
                metrics['rolling_character_retention'] = retained / len(prev_chars)
            else:
                # Division by zero - retention is undefined, not 0
                metrics['rolling_character_retention'] = None

            if len(prev_rels) > 0:
                retained = len(current_rels & prev_rels)
                metrics['rolling_relationship_retention'] = retained / len(prev_rels)
            else:
                # Division by zero - retention is undefined, not 0
                metrics['rolling_relationship_retention'] = None
        else:
            # Chapter 1 has no previous chapter - undefined
            metrics['rolling_character_retention'] = None
            metrics['rolling_relationship_retention'] = None

        # Cumulative retention
        # Set to None if there are no entities at all (current + historical)
        if len(all_characters_ever) > 0 or len(current_chars) > 0:
            active = len(current_chars & all_characters_ever)
            total = len(all_characters_ever) + len(current_chars - all_characters_ever)
            metrics['cumulative_character_retention'] = active / total if total > 0 else None
        else:
            # No entities ever - retention is undefined
            metrics['cumulative_character_retention'] = None

        if len(all_relationships_ever) > 0 or len(current_rels) > 0:
            active = len(current_rels & all_relationships_ever)
            total = len(all_relationships_ever) + len(current_rels - all_relationships_ever)
            metrics['cumulative_relationship_retention'] = active / total if total > 0 else None
        else:
            # No entities ever - retention is undefined
            metrics['cumulative_relationship_retention'] = None

        return metrics

    def _extract_cooccurrence_from_doc(
        self,
        doc,
        characters: Set[Character],
        window_size: int = 5
    ) -> Set[Relationship]:
        """Extract co-occurrence relationships from a pre-processed spaCy doc."""
        relationships = []
        char_names = {c.canonical_name for c in characters}
        sentences = list(doc.sents)

        for i, sent in enumerate(sentences):
            window_start = max(0, i - window_size // 2)
            window_end = min(len(sentences), i + window_size // 2 + 1)

            window_chars = set()
            for s in sentences[window_start:window_end]:
                for ent in s.ents:
                    if ent.label_ == "PERSON":
                        canonical = self.extractor.normalizer.normalize(ent.text)
                        if canonical in char_names:
                            window_chars.add(canonical)

            window_chars = list(window_chars)
            for j in range(len(window_chars)):
                for k in range(j + 1, len(window_chars)):
                    relationships.append(Relationship(
                        source=window_chars[j],
                        target=window_chars[k],
                        rel_type="co-occurrence"
                    ))

        rel_counter = Counter(relationships)
        return {Relationship(r.source, r.target, r.rel_type, count)
                for r, count in rel_counter.items()}

    def _extract_dependency_from_doc(
        self,
        doc,
        characters: Set[Character]
    ) -> Set[Relationship]:
        """Extract dependency relationships from a pre-processed spaCy doc."""
        relationships = []
        char_names = {c.canonical_name for c in characters}

        token_to_char = {}
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                canonical = self.extractor.normalizer.normalize(ent.text)
                if canonical in char_names:
                    for token in ent:
                        token_to_char[token.i] = canonical

        for token in doc:
            if token.pos_ == "VERB":
                subj = None
                obj = None

                for child in token.children:
                    if child.dep_ in ["nsubj", "nsubjpass"]:
                        if child.i in token_to_char:
                            subj = token_to_char[child.i]
                    elif child.dep_ in ["dobj", "pobj", "dative"]:
                        if child.i in token_to_char:
                            obj = token_to_char[child.i]

                if subj and obj and subj != obj:
                    relationships.append(Relationship(
                        source=subj,
                        target=obj,
                        rel_type=f"verb:{token.lemma_}"
                    ))

        rel_counter = Counter(relationships)
        return {Relationship(r.source, r.target, r.rel_type, count)
                for r, count in rel_counter.items()}

    def analyze_all_stories(self) -> List[Dict]:
        """Analyze all stories."""
        story_dirs = self.get_story_directories()
        print(story_dirs)
        all_metrics = []

        print(f"\nAnalyzing {len(story_dirs)} stories")
        print()

        for i, story_dir in enumerate(story_dirs, 1):
            print(f"  [{i}/{len(story_dirs)}]", end=" ")
            metrics = self.analyze_story(story_dir)
            if metrics:
                all_metrics.append(metrics)

        print()
        print(f"Analysis complete! Processed {len(all_metrics)} stories.")
        return all_metrics

    def export_to_csv(self, all_metrics: List[Dict], output_dir: str):
        """Export metrics to CSV files."""
        output_path = Path(output_dir)

        # Character retention
        # Note: Exclude Chapter 1 - retention metrics are undefined without a baseline
        char_csv = output_path / 'text_character_retention.csv'
        with open(char_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'story', 'chapter', 'total_characters', 'new_characters',
                'ch1_retention', 'rolling_retention', 'cumulative_retention'
            ])

            for story in all_metrics:
                for ch in story['chapters']:
                    # Skip Chapter 1 - no baseline for retention calculations
                    if ch['chapter'] == 1:
                        continue

                    writer.writerow([
                        story['story'],
                        ch['chapter'],
                        ch['total_characters'],
                        ch['new_characters'],
                        ch['ch1_character_retention'],
                        ch['rolling_character_retention'],
                        ch['cumulative_character_retention']
                    ])

        print(f"Character metrics saved to: {char_csv}")

        # Relationship retention
        # Note: Exclude Chapter 1 - retention metrics are undefined without a baseline
        rel_csv = output_path / 'text_relationship_retention.csv'
        with open(rel_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'story', 'chapter', 'total_relationships', 'new_relationships',
                'ch1_retention', 'rolling_retention', 'cumulative_retention'
            ])

            for story in all_metrics:
                for ch in story['chapters']:
                    # Skip Chapter 1 - no baseline for retention calculations
                    if ch['chapter'] == 1:
                        continue

                    writer.writerow([
                        story['story'],
                        ch['chapter'],
                        ch['total_relationships'],
                        ch['new_relationships'],
                        ch['ch1_relationship_retention'],
                        ch['rolling_relationship_retention'],
                        ch['cumulative_relationship_retention']
                    ])

        print(f"Relationship metrics saved to: {rel_csv}")


def main():

    script_dir = Path(__file__).parent
    stories_path = script_dir.parent / 'storiesKG'
    output_dir = script_dir / 'kg_results'

    analyzer = TextBasedRetentionAnalyzer(stories_path)
    all_metrics = analyzer.analyze_all_stories()

    print()
    print("=" * 70)
    print("EXPORTING RESULTS")
    print("=" * 70)
    print()

    analyzer.export_to_csv(all_metrics, output_dir)

    print()
    print("=" * 70)
    print("COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
