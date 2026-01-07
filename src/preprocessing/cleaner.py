"""
Data Cleaning and Preprocessing Module

Handles normalization, deduplication, and data quality checks for bibliometric data.
"""

import re
import unicodedata
from typing import List, Dict, Optional, Set, Tuple
from collections import Counter

import pandas as pd
import numpy as np
from tqdm import tqdm


class DataCleaner:
    """Cleaner for bibliometric data from WoS exports."""

    def __init__(self, df: pd.DataFrame):
        """
        Initialize cleaner with DataFrame.

        Args:
            df: DataFrame from WoS parser
        """
        self.df = df.copy()
        self.cleaning_log = []

    def clean_all(self) -> pd.DataFrame:
        """
        Run all cleaning steps.

        Returns:
            Cleaned DataFrame
        """
        self._log("Starting data cleaning pipeline")
        initial_count = len(self.df)

        # Step 1: Remove exact duplicates
        self.df = self._remove_duplicates()

        # Step 2: Normalize text fields
        self.df = self._normalize_text_fields()

        # Step 3: Clean and standardize authors
        self.df = self._clean_authors()

        # Step 4: Clean keywords
        self.df = self._clean_keywords()

        # Step 5: Standardize institutions and countries
        self.df = self._standardize_affiliations()

        # Step 6: Clean abstracts
        self.df = self._clean_abstracts()

        # Step 7: Validate and fix data types
        self.df = self._validate_data_types()

        # Step 8: Add computed fields
        self.df = self._add_computed_fields()

        # Step 9: Quality flags
        self.df = self._add_quality_flags()

        final_count = len(self.df)
        self._log(f"Cleaning complete: {initial_count} -> {final_count} records")

        return self.df

    def _log(self, message: str):
        """Add message to cleaning log."""
        self.cleaning_log.append(message)
        print(f"[Cleaner] {message}")

    def _remove_duplicates(self) -> pd.DataFrame:
        """Remove duplicate records based on WoS ID and DOI."""
        df = self.df

        initial = len(df)

        # Remove exact duplicates by WoS ID
        if 'wos_id' in df.columns:
            df = df.drop_duplicates(subset=['wos_id'], keep='first')
            self._log(f"Removed {initial - len(df)} duplicates by WoS ID")

        # Check for potential duplicates by title similarity
        # (keeping first occurrence)
        if 'title' in df.columns:
            df['title_normalized'] = df['title'].apply(self._normalize_title)
            title_dups = df.duplicated(subset=['title_normalized'], keep='first')
            if title_dups.sum() > 0:
                self._log(f"Found {title_dups.sum()} potential duplicates by title")
                # Keep them but flag
                df['potential_duplicate'] = title_dups
            df = df.drop(columns=['title_normalized'])

        return df

    def _normalize_title(self, title: str) -> str:
        """Normalize title for deduplication."""
        if pd.isna(title):
            return ''
        # Lowercase, remove punctuation, collapse whitespace
        title = str(title).lower()
        title = re.sub(r'[^\w\s]', '', title)
        title = re.sub(r'\s+', ' ', title).strip()
        return title

    def _normalize_text_fields(self) -> pd.DataFrame:
        """Normalize Unicode in text fields."""
        df = self.df

        text_fields = ['title', 'abstract', 'source', 'publisher']

        for field in text_fields:
            if field in df.columns:
                df[field] = df[field].apply(self._normalize_unicode)

        return df

    def _normalize_unicode(self, text: str) -> Optional[str]:
        """Normalize Unicode text."""
        if pd.isna(text):
            return None
        text = str(text)
        # NFKC normalization
        text = unicodedata.normalize('NFKC', text)
        # Replace common problematic characters
        text = text.replace('\u2019', "'")  # Right single quote
        text = text.replace('\u2018', "'")  # Left single quote
        text = text.replace('\u201c', '"')  # Left double quote
        text = text.replace('\u201d', '"')  # Right double quote
        text = text.replace('\u2013', '-')  # En dash
        text = text.replace('\u2014', '--')  # Em dash
        return text.strip()

    def _clean_authors(self) -> pd.DataFrame:
        """Clean and standardize author names."""
        df = self.df

        if 'authors_list' in df.columns:
            df['authors_cleaned'] = df['authors_list'].apply(self._clean_author_list)
            df['first_author'] = df['authors_cleaned'].apply(
                lambda x: x[0] if x else None
            )
            df['last_author'] = df['authors_cleaned'].apply(
                lambda x: x[-1] if x else None
            )

        return df

    def _clean_author_list(self, authors: List[str]) -> List[str]:
        """Clean list of author names."""
        if not authors:
            return []

        cleaned = []
        for author in authors:
            if not author:
                continue
            # Normalize unicode
            author = unicodedata.normalize('NFKC', author)
            # Strip whitespace
            author = author.strip()
            # Remove multiple spaces
            author = re.sub(r'\s+', ' ', author)
            if author:
                cleaned.append(author)

        return cleaned

    def _clean_keywords(self) -> pd.DataFrame:
        """Clean and standardize keywords."""
        df = self.df

        for field in ['keywords_author_list', 'keywords_plus_list']:
            if field in df.columns:
                cleaned_field = field.replace('_list', '_cleaned')
                df[cleaned_field] = df[field].apply(self._clean_keyword_list)

        # Create combined keywords field
        if 'keywords_author_cleaned' in df.columns:
            author_kw = df['keywords_author_cleaned']
        elif 'keywords_author_list' in df.columns:
            author_kw = df['keywords_author_list']
        else:
            author_kw = pd.Series([[]] * len(df))

        if 'keywords_plus_cleaned' in df.columns:
            plus_kw = df['keywords_plus_cleaned']
        elif 'keywords_plus_list' in df.columns:
            plus_kw = df['keywords_plus_list']
        else:
            plus_kw = pd.Series([[]] * len(df))

        df['keywords_all'] = author_kw.combine(
            plus_kw,
            lambda a, b: list(set((a or []) + (b or [])))
        )

        return df

    def _clean_keyword_list(self, keywords: List[str]) -> List[str]:
        """Clean list of keywords."""
        if not keywords:
            return []

        cleaned = []
        for kw in keywords:
            if not kw:
                continue
            # Lowercase
            kw = kw.lower().strip()
            # Normalize unicode
            kw = unicodedata.normalize('NFKC', kw)
            # Remove leading/trailing punctuation
            kw = kw.strip('.,;:')
            # Skip very short keywords
            if len(kw) >= 2:
                cleaned.append(kw)

        # Remove duplicates while preserving order
        seen = set()
        unique = []
        for kw in cleaned:
            if kw not in seen:
                seen.add(kw)
                unique.append(kw)

        return unique

    def _standardize_affiliations(self) -> pd.DataFrame:
        """Standardize institution names and extract countries."""
        df = self.df

        # Countries should already be extracted by parser
        # Clean them up
        if 'countries' in df.columns:
            df['countries_cleaned'] = df['countries'].apply(self._clean_country_list)
            df['primary_country'] = df['countries_cleaned'].apply(
                lambda x: x[0] if x else None
            )
            df['num_countries'] = df['countries_cleaned'].apply(
                lambda x: len(x) if x else 0
            )
            df['international_collab'] = df['num_countries'] > 1

        # Extract and clean organizations
        if 'organizations' in df.columns:
            df['organizations_list'] = df['organizations'].apply(self._parse_organizations)

        return df

    def _clean_country_list(self, countries: List[str]) -> List[str]:
        """Clean and deduplicate country list."""
        if not countries:
            return []

        cleaned = []
        seen = set()

        for country in countries:
            if not country:
                continue
            country = country.strip()
            country_lower = country.lower()
            if country_lower not in seen and len(country) > 1:
                seen.add(country_lower)
                cleaned.append(country)

        return cleaned

    def _parse_organizations(self, org_str: str) -> List[str]:
        """Parse organizations string into list."""
        if pd.isna(org_str) or not org_str:
            return []

        # Organizations are typically semicolon or newline separated
        orgs = re.split(r'[;\n]', str(org_str))
        return [o.strip() for o in orgs if o.strip()]

    def _clean_abstracts(self) -> pd.DataFrame:
        """Clean abstract text."""
        df = self.df

        if 'abstract' in df.columns:
            df['abstract_cleaned'] = df['abstract'].apply(self._clean_abstract)
            df['abstract_length'] = df['abstract_cleaned'].apply(
                lambda x: len(x.split()) if x else 0
            )
            df['has_abstract'] = df['abstract_cleaned'].notna() & (df['abstract_cleaned'] != '')

        return df

    def _clean_abstract(self, abstract: str) -> Optional[str]:
        """Clean abstract text."""
        if pd.isna(abstract) or not abstract:
            return None

        text = str(abstract)

        # Normalize unicode
        text = unicodedata.normalize('NFKC', text)

        # Remove copyright notices
        text = re.sub(r'©.*?\d{4}.*?(?=\.|$)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\(C\)\s*\d{4}.*?(?=\.|$)', '', text, flags=re.IGNORECASE)

        # Remove "Abstract:" prefix if present
        text = re.sub(r'^Abstract\s*[:.]?\s*', '', text, flags=re.IGNORECASE)

        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text if text else None

    def _validate_data_types(self) -> pd.DataFrame:
        """Validate and fix data types."""
        df = self.df

        # Ensure numeric fields are numeric
        numeric_fields = {
            'pub_year': 'Int64',
            'times_cited': 'Int64',
            'total_times_cited': 'Int64',
            'num_references': 'Int64',
            'page_count': 'Int64',
            'num_authors': 'Int64',
        }

        for field, dtype in numeric_fields.items():
            if field in df.columns:
                df[field] = pd.to_numeric(df[field], errors='coerce').astype(dtype)

        # Validate year range
        if 'pub_year' in df.columns:
            current_year = 2026
            invalid_years = (df['pub_year'] < 1900) | (df['pub_year'] > current_year)
            if invalid_years.sum() > 0:
                self._log(f"Found {invalid_years.sum()} records with invalid years")
                df.loc[invalid_years, 'pub_year'] = pd.NA

        return df

    def _add_computed_fields(self) -> pd.DataFrame:
        """Add computed fields for analysis."""
        df = self.df

        # Time period classification
        if 'pub_year' in df.columns:
            df['decade'] = (df['pub_year'] // 10 * 10).astype('Int64')

            # Define time periods for temporal analysis
            year_min = df['pub_year'].min()
            year_max = df['pub_year'].max()

            if pd.notna(year_min) and pd.notna(year_max):
                year_range = year_max - year_min
                period_length = year_range // 3

                def assign_period(year):
                    if pd.isna(year):
                        return None
                    if year <= year_min + period_length:
                        return 'early'
                    elif year <= year_min + 2 * period_length:
                        return 'middle'
                    else:
                        return 'recent'

                df['time_period'] = df['pub_year'].apply(assign_period)

        # Citation metrics
        if 'times_cited' in df.columns and 'pub_year' in df.columns:
            current_year = 2026
            df['years_since_pub'] = current_year - df['pub_year']
            df['citations_per_year'] = df.apply(
                lambda row: row['times_cited'] / max(1, row['years_since_pub'])
                if pd.notna(row['times_cited']) and pd.notna(row['years_since_pub'])
                else None,
                axis=1
            )

        # Document type classification
        if 'document_type' in df.columns:
            df['is_article'] = df['document_type'].str.contains(
                'Article', case=False, na=False
            )
            df['is_review'] = df['document_type'].str.contains(
                'Review', case=False, na=False
            )

        return df

    def _add_quality_flags(self) -> pd.DataFrame:
        """Add data quality flags."""
        df = self.df

        # Completeness score
        key_fields = ['title', 'abstract', 'keywords_all', 'pub_year', 'source']
        df['completeness_score'] = 0

        for field in key_fields:
            if field in df.columns:
                if field == 'keywords_all':
                    has_field = df[field].apply(lambda x: len(x) > 0 if x else False)
                else:
                    has_field = df[field].notna() & (df[field] != '')
                df['completeness_score'] += has_field.astype(int)

        df['completeness_score'] = df['completeness_score'] / len(key_fields)

        # Quality tier
        df['quality_tier'] = pd.cut(
            df['completeness_score'],
            bins=[0, 0.4, 0.7, 1.0],
            labels=['low', 'medium', 'high']
        )

        return df

    def get_cleaning_report(self) -> Dict:
        """Get report on cleaning operations."""
        return {
            'log': self.cleaning_log,
            'records_final': len(self.df),
            'completeness_stats': {
                'mean': self.df['completeness_score'].mean() if 'completeness_score' in self.df.columns else None,
                'quality_tiers': self.df['quality_tier'].value_counts().to_dict() if 'quality_tier' in self.df.columns else None
            }
        }

    def export_cleaned_data(self, output_dir: str):
        """Export cleaned data to CSV and JSON."""
        from pathlib import Path
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Export to CSV (excluding list columns for CSV compatibility)
        list_columns = [col for col in self.df.columns
                       if self.df[col].apply(lambda x: isinstance(x, list)).any()]

        csv_df = self.df.drop(columns=list_columns, errors='ignore')
        csv_df.to_csv(output_path / 'cleaned_dataset.csv', index=False)
        self._log(f"Exported CSV to {output_path / 'cleaned_dataset.csv'}")

        # Export full data to JSON
        self.df.to_json(
            output_path / 'cleaned_dataset.json',
            orient='records',
            indent=2
        )
        self._log(f"Exported JSON to {output_path / 'cleaned_dataset.json'}")


def clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to clean a DataFrame.

    Args:
        df: Input DataFrame from WoS parser

    Returns:
        Tuple of (cleaned DataFrame, cleaning report)
    """
    cleaner = DataCleaner(df)
    cleaned_df = cleaner.clean_all()
    report = cleaner.get_cleaning_report()
    return cleaned_df, report
