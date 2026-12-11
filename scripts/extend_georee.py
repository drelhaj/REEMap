"""Reproduce source-family screening and paired catalogue coverage from the final run ZIP."""
import argparse
import csv
import gzip
import io
from pathlib import Path
from collections import Counter, defaultdict
from zipfile import ZipFile
import pandas as pd


def source_family(path):
    parts = path.split('/')
    # Results and processed folders store separate pipelines one level deeper.
    depth = 3 if parts[1] in {'results', 'processed'} else 2
    return '/'.join(parts[:depth])


def run(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        def read(name):
            return pd.read_csv(z.open(name), keep_default_na=False)

        funnel = read('geography/country_funnel.csv')
        fields = read('geography/field_screen.csv')
        assert not fields.duplicated(['row_id', 'arm']).any()
        pair = fields.pivot(index=['country', 'label', 'row_id'], columns='arm', values='context').reset_index()
        assert len(pair) == funnel.records.sum() and not pair.isna().any().any()
        explicit = pair.loc[pair.label == 'explicit'].copy()
        explicit['gained'] = (explicit.geological_fields == 0) & (explicit.plus_REE_Mins == 1)
        explicit['lost'] = (explicit.geological_fields == 1) & (explicit.plus_REE_Mins == 0)
        grouped = explicit.groupby('country')[['geological_fields','plus_REE_Mins','gained','lost']].sum()
        results = funnel.merge(grouped, on='country', how='left', validate='one_to_one')
        assert results.loc[results.explicit > 0, 'gained'].notna().all()
        results.to_csv(output / 'country_results.csv', index=False)
        metrics = read('archive/12_metrics.csv')
        metrics.to_csv(output / 'country_spatial_scores.csv.gz', compression='gzip', index=False)
        for file in ['spatial/global_sensitivity.csv','spatial/target_decomposition.csv','geography/setting_sensitivity.csv','geography/host_country_contrasts.csv','spatial/paired_inference.csv','corpus/text_sensitivity.csv']:
            (output / Path(file).name).write_bytes(z.read(file))

        seen = defaultdict(set)
        counts = defaultdict(Counter)
        rules = ['broad','context','strict']
        full = set()
        with z.open('corpus/screened_records.csv.gz') as raw, gzip.GzipFile(fileobj=raw) as data:
            for row in csv.DictReader(io.TextIOWrapper(data, encoding='utf-8-sig')):
                family = source_family(row['source'])
                digest = row['text_sha256']
                if digest in seen[family]:
                    continue
                seen[family].add(digest)
                counts[family]['texts'] += 1
                for rule in rules:
                    counts[family][rule] += int(row['n_' + rule]) > 0
                full.add(digest)
        assert len(full) == 232240
        pd.DataFrame.from_dict(counts, orient='index').rename_axis('source_family').sort_values('texts', ascending=False).to_csv(output / 'source_families.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'data/extension')
    args = parser.parse_args()
    run(args.archive, args.output)
