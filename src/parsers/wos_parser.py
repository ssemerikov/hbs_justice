"""
Web of Science Plain Text Parser

Parses WoS export files in tagged format (Full Record and Cited References).
Handles multi-line fields, UTF-8 BOM, and complex cited reference parsing.
"""

import re
import unicodedata
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

import pandas as pd
from tqdm import tqdm


class WoSParser:
    """Parser for Web of Science plain text export files."""

    # WoS field codes and their descriptions
    FIELD_MAP = {
        'PT': 'publication_type',
        'AU': 'authors_abbrev',
        'AF': 'authors_full',
        'TI': 'title',
        'SO': 'source',
        'LA': 'language',
        'DT': 'document_type',
        'DE': 'keywords_author',
        'ID': 'keywords_plus',
        'AB': 'abstract',
        'C1': 'addresses',
        'C3': 'organizations',
        'RP': 'reprint_address',
        'EM': 'email',
        'OI': 'orcid',
        'FU': 'funding',
        'FX': 'funding_text',
        'CR': 'cited_references',
        'NR': 'num_references',
        'TC': 'times_cited',
        'Z9': 'total_times_cited',
        'U1': 'usage_180days',
        'U2': 'usage_since_2013',
        'PU': 'publisher',
        'PI': 'publisher_city',
        'PA': 'publisher_address',
        'SN': 'issn',
        'EI': 'eissn',
        'BN': 'isbn',
        'J9': 'journal_abbrev',
        'JI': 'journal_iso',
        'PD': 'pub_date',
        'PY': 'pub_year',
        'VL': 'volume',
        'IS': 'issue',
        'BP': 'begin_page',
        'EP': 'end_page',
        'PG': 'page_count',
        'AR': 'article_number',
        'DI': 'doi',
        'WC': 'wos_categories',
        'WE': 'wos_index',
        'SC': 'research_areas',
        'GA': 'document_delivery_number',
        'UT': 'wos_id',
        'PM': 'pubmed_id',
        'OA': 'open_access',
        'DA': 'date_added',
    }

    def __init__(self, file_paths: List[str]):
        """
        Initialize parser with list of WoS export file paths.

        Args:
            file_paths: List of paths to WoS plain text export files
        """
        self.file_paths = [Path(p) for p in file_paths]
        self.records = []
        self.parse_errors = []

    def parse_all(self) -> pd.DataFrame:
        """
        Parse all WoS files and return unified DataFrame.

        Returns:
            DataFrame with all parsed records
        """
        all_records = []

        for file_path in tqdm(self.file_paths, desc="Parsing WoS files"):
            if not file_path.exists():
                print(f"Warning: File not found: {file_path}")
                continue
            records = self._parse_file(file_path)
            all_records.extend(records)

        self.records = all_records
        df = pd.DataFrame(all_records)

        # Post-processing
        df = self._post_process(df)

        return df

    def _parse_file(self, file_path: Path) -> List[Dict]:
        """Parse a single WoS file."""
        records = []

        # Read file with UTF-8 encoding
        with open(file_path, 'r', encoding='utf-8-sig') as f:
            content = f.read()

        # Remove BOM if present
        content = self._clean_utf8_bom(content)

        # Split into records (each ends with 'ER')
        raw_records = re.split(r'\nER\s*\n', content)

        for raw_record in raw_records:
            raw_record = raw_record.strip()
            if not raw_record or raw_record.startswith('FN ') or raw_record.startswith('VR '):
                continue

            try:
                record = self._parse_record(raw_record)
                if record and record.get('wos_id'):
                    records.append(record)
            except Exception as e:
                self.parse_errors.append({
                    'file': str(file_path),
                    'error': str(e),
                    'record_preview': raw_record[:200]
                })

        return records

    def _parse_record(self, raw_record: str) -> Dict:
        """Parse a single record into a dictionary."""
        record = {}
        lines = raw_record.split('\n')

        current_field = None
        current_value = []

        for line in lines:
            # Skip header lines
            if line.startswith('FN ') or line.startswith('VR '):
                continue

            # Check if this is a new field (2-letter code at start)
            if len(line) >= 2 and line[0:2].isupper() and (len(line) == 2 or line[2] == ' '):
                # Save previous field
                if current_field:
                    record[current_field] = '\n'.join(current_value).strip()

                # Start new field
                field_code = line[0:2]
                current_field = self.FIELD_MAP.get(field_code, field_code.lower())
                current_value = [line[3:] if len(line) > 3 else '']

            # Check for continuation line (starts with 3 spaces)
            elif line.startswith('   ') and current_field:
                current_value.append(line[3:])

            # Other continuation patterns
            elif current_field and line.strip():
                current_value.append(line.strip())

        # Save last field
        if current_field:
            record[current_field] = '\n'.join(current_value).strip()

        return record

    def _clean_utf8_bom(self, text: str) -> str:
        """Remove UTF-8 BOM and normalize text."""
        # Remove BOM
        if text.startswith('\ufeff'):
            text = text[1:]
        # Normalize unicode
        text = unicodedata.normalize('NFKC', text)
        return text

    def _post_process(self, df: pd.DataFrame) -> pd.DataFrame:
        """Post-process the DataFrame."""
        if df.empty:
            return df

        # Convert numeric fields
        numeric_fields = ['pub_year', 'times_cited', 'total_times_cited',
                         'num_references', 'page_count', 'usage_180days',
                         'usage_since_2013']
        for field in numeric_fields:
            if field in df.columns:
                df[field] = pd.to_numeric(df[field], errors='coerce')

        # Parse authors into lists
        if 'authors_full' in df.columns:
            df['authors_list'] = df['authors_full'].apply(self._parse_author_list)
            df['num_authors'] = df['authors_list'].apply(lambda x: len(x) if x else 0)

        # Parse keywords into lists
        if 'keywords_author' in df.columns:
            df['keywords_author_list'] = df['keywords_author'].apply(self._parse_keywords)
        if 'keywords_plus' in df.columns:
            df['keywords_plus_list'] = df['keywords_plus'].apply(self._parse_keywords)

        # Parse cited references
        if 'cited_references' in df.columns:
            df['cited_refs_list'] = df['cited_references'].apply(self._parse_cited_references)
            df['cited_refs_parsed'] = df['cited_references'].apply(self._parse_cited_refs_detailed)

        # Extract countries from addresses
        if 'addresses' in df.columns:
            df['countries'] = df['addresses'].apply(self._extract_countries)

        # Parse WoS categories into lists
        if 'wos_categories' in df.columns:
            df['wos_categories_list'] = df['wos_categories'].apply(
                lambda x: [c.strip() for c in str(x).split(';')] if pd.notna(x) else []
            )

        # Parse research areas into lists
        if 'research_areas' in df.columns:
            df['research_areas_list'] = df['research_areas'].apply(
                lambda x: [c.strip() for c in str(x).split(';')] if pd.notna(x) else []
            )

        return df

    def _parse_author_list(self, authors_str: str) -> List[str]:
        """Parse author string into list of author names."""
        if pd.isna(authors_str) or not authors_str:
            return []
        authors = authors_str.split('\n')
        return [a.strip() for a in authors if a.strip()]

    def _parse_keywords(self, keywords_str: str) -> List[str]:
        """Parse keywords string into list."""
        if pd.isna(keywords_str) or not keywords_str:
            return []
        # Keywords are semicolon-separated
        keywords = re.split(r';\s*', keywords_str)
        return [k.strip().lower() for k in keywords if k.strip()]

    def _parse_cited_references(self, cr_str: str) -> List[str]:
        """Parse cited references into list of raw reference strings."""
        if pd.isna(cr_str) or not cr_str:
            return []
        refs = cr_str.split('\n')
        return [r.strip() for r in refs if r.strip()]

    def _parse_cited_refs_detailed(self, cr_str: str) -> List[Dict]:
        """Parse cited references into structured dictionaries."""
        if pd.isna(cr_str) or not cr_str:
            return []

        refs = []
        raw_refs = cr_str.split('\n')

        for raw_ref in raw_refs:
            raw_ref = raw_ref.strip()
            if not raw_ref:
                continue

            ref = self._parse_single_reference(raw_ref)
            if ref:
                refs.append(ref)

        return refs

    def _parse_single_reference(self, ref_str: str) -> Optional[Dict]:
        """Parse a single cited reference string."""
        ref = {'raw': ref_str}

        # Common patterns in WoS cited references:
        # Author, Year, Journal, Volume, Page, DOI

        parts = ref_str.split(', ')
        if not parts:
            return ref

        # First part is usually author
        ref['first_author'] = parts[0].strip()

        # Look for year (4-digit number)
        year_match = re.search(r'\b(19|20)\d{2}\b', ref_str)
        if year_match:
            ref['year'] = int(year_match.group())

        # Look for DOI
        doi_match = re.search(r'DOI\s+(10\.\d{4,}/[^\s,]+)', ref_str)
        if doi_match:
            ref['doi'] = doi_match.group(1)

        # Look for volume (V followed by number)
        vol_match = re.search(r'\bV(\d+)\b', ref_str)
        if vol_match:
            ref['volume'] = vol_match.group(1)

        # Look for page (P followed by number)
        page_match = re.search(r'\bP(\d+)\b', ref_str)
        if page_match:
            ref['page'] = page_match.group(1)

        # Try to extract journal (usually in middle, capitalized)
        # This is heuristic and may not always work
        if len(parts) > 2:
            potential_journal = parts[2] if len(parts) > 2 else None
            if potential_journal and not re.match(r'^[VP]\d', potential_journal):
                ref['journal'] = potential_journal.strip()

        return ref

    def _extract_countries(self, addresses_str: str) -> List[str]:
        """Extract country names from address string."""
        if pd.isna(addresses_str) or not addresses_str:
            return []

        countries = set()

        # Common country patterns (country is usually last in address)
        # Addresses are typically formatted as: [Author] Institution, City, Country.

        # Split by institution blocks
        addr_blocks = re.split(r'\.\s*\[', addresses_str)

        for block in addr_blocks:
            # Get last part after comma (usually country)
            parts = block.split(',')
            if parts:
                potential_country = parts[-1].strip().rstrip('.')
                # Clean up
                potential_country = re.sub(r'\[.*?\]', '', potential_country).strip()
                if potential_country and len(potential_country) > 2:
                    # Normalize common variations
                    country = self._normalize_country(potential_country)
                    if country:
                        countries.add(country)

        return list(countries)

    def _normalize_country(self, country: str) -> Optional[str]:
        """Normalize country name."""
        country = country.strip().upper()

        # Common normalizations
        normalizations = {
            'USA': 'United States',
            'U.S.A.': 'United States',
            'UNITED STATES': 'United States',
            'UNITED STATES OF AMERICA': 'United States',
            'UK': 'United Kingdom',
            'U.K.': 'United Kingdom',
            'UNITED KINGDOM': 'United Kingdom',
            'ENGLAND': 'United Kingdom',
            'SCOTLAND': 'United Kingdom',
            'WALES': 'United Kingdom',
            'NORTHERN IRELAND': 'United Kingdom',
            'PEOPLES R CHINA': 'China',
            "PEOPLE'S REPUBLIC OF CHINA": 'China',
            'P.R. CHINA': 'China',
            'CHINA': 'China',
            'TAIWAN': 'Taiwan',
            'RUSSIA': 'Russia',
            'RUSSIAN FEDERATION': 'Russia',
            'SOUTH KOREA': 'South Korea',
            'KOREA': 'South Korea',
            'REPUBLIC OF KOREA': 'South Korea',
            'GERMANY': 'Germany',
            'FRANCE': 'France',
            'SPAIN': 'Spain',
            'ITALY': 'Italy',
            'CANADA': 'Canada',
            'AUSTRALIA': 'Australia',
            'NETHERLANDS': 'Netherlands',
            'THE NETHERLANDS': 'Netherlands',
            'BRAZIL': 'Brazil',
            'JAPAN': 'Japan',
            'SWEDEN': 'Sweden',
            'SWITZERLAND': 'Switzerland',
            'SOUTH AFRICA': 'South Africa',
            'INDIA': 'India',
            'MEXICO': 'Mexico',
            'NEW ZEALAND': 'New Zealand',
            'NORWAY': 'Norway',
            'DENMARK': 'Denmark',
            'FINLAND': 'Finland',
            'BELGIUM': 'Belgium',
            'AUSTRIA': 'Austria',
            'IRELAND': 'Ireland',
            'PORTUGAL': 'Portugal',
            'ISRAEL': 'Israel',
            'SINGAPORE': 'Singapore',
            'HONG KONG': 'Hong Kong',
            'MALAYSIA': 'Malaysia',
            'TURKEY': 'Turkey',
            'POLAND': 'Poland',
            'GREECE': 'Greece',
            'CZECH REPUBLIC': 'Czech Republic',
            'HUNGARY': 'Hungary',
            'ARGENTINA': 'Argentina',
            'CHILE': 'Chile',
            'COLOMBIA': 'Colombia',
            'NIGERIA': 'Nigeria',
            'EGYPT': 'Egypt',
            'PAKISTAN': 'Pakistan',
            'INDONESIA': 'Indonesia',
            'PHILIPPINES': 'Philippines',
            'THAILAND': 'Thailand',
            'VIETNAM': 'Vietnam',
            'UKRAINE': 'Ukraine',
        }

        return normalizations.get(country, country.title() if len(country) > 2 else None)

    def get_statistics(self) -> Dict:
        """Get parsing statistics."""
        df = pd.DataFrame(self.records) if self.records else pd.DataFrame()

        stats = {
            'total_records': len(self.records),
            'parse_errors': len(self.parse_errors),
            'files_processed': len(self.file_paths),
        }

        if not df.empty:
            # Field completeness
            stats['field_completeness'] = {}
            for col in df.columns:
                non_null = df[col].notna().sum()
                stats['field_completeness'][col] = {
                    'count': int(non_null),
                    'percentage': round(non_null / len(df) * 100, 1)
                }

            # Year range
            if 'pub_year' in df.columns:
                stats['year_range'] = {
                    'min': int(df['pub_year'].min()) if df['pub_year'].notna().any() else None,
                    'max': int(df['pub_year'].max()) if df['pub_year'].notna().any() else None
                }

            # Document types
            if 'document_type' in df.columns:
                stats['document_types'] = df['document_type'].value_counts().to_dict()

        return stats


def parse_wos_files(file_paths: List[str]) -> Tuple[pd.DataFrame, Dict]:
    """
    Convenience function to parse WoS files.

    Args:
        file_paths: List of paths to WoS export files

    Returns:
        Tuple of (DataFrame, statistics dict)
    """
    parser = WoSParser(file_paths)
    df = parser.parse_all()
    stats = parser.get_statistics()
    return df, stats


if __name__ == '__main__':
    # Test parsing
    import sys

    if len(sys.argv) > 1:
        files = sys.argv[1:]
    else:
        # Default test files
        files = [
            'data/WoS_MultilingualJustice_Education_20250612_batch1.txt',
            'data/WoS_MultilingualJustice_Education_20250612_batch2.txt',
            'data/WoS_MultilingualJustice_Education_20250612_batch3.txt',
            'data/WoS_MultilingualJustice_Education_20250612_batch4.txt',
        ]

    df, stats = parse_wos_files(files)
    print(f"\nParsed {stats['total_records']} records")
    print(f"Year range: {stats.get('year_range', 'N/A')}")
    print(f"\nDocument types:")
    for dt, count in stats.get('document_types', {}).items():
        print(f"  {dt}: {count}")
