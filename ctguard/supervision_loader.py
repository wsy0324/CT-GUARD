"""Strict offline target lookup; none of the GT metadata becomes model features."""
from pathlib import Path
import warnings
from .utils import ROOT, read_json, read_episodes, fingerprint


class PropagationSidecarIndex:
    def __init__(self, episodes, directory, explicit_override=None):
        directory = Path(directory)
        config = read_json(directory/'config.json') if (directory/'config.json').exists() else {}
        explicit = explicit_override or config.get('propagation_sidecar')
        local = directory/'supervision_sidecars.jsonl'
        if explicit:
            paths = [Path(explicit)]
        elif local.exists():
            paths = [local]
        else:
            paths = sorted((ROOT/'outputs').glob('*/supervision_sidecars.jsonl'))
        self.rows, self.origins, self.files = {}, {}, []
        wanted = {e['episode_id'] for e in episodes}
        for path in paths:
            if not path.exists():
                raise ValueError(f'Explicit propagation sidecar missing: {path}')
            for sidecar in read_episodes(path):
                eid = sidecar['episode_id']
                if eid not in wanted:
                    continue
                self.files.append(str(path))
                if sidecar.get('source_file'):
                    origin = next((e for e in read_episodes(sidecar['source_file']) if e['episode_id']==eid),None)
                    if origin is None:
                        raise ValueError('Sidecar original episode is missing')
                    self.origins[eid] = fingerprint(origin)
                for row in sidecar['agent_rounds']:
                    key = (eid,row['round'],row['agent_id'])
                    if 'abnormal_label' not in row or 'valid_mask' not in row:
                        raise ValueError('Propagation sidecar missing main abnormal_label/valid_mask; legacy fallback prohibited')
                    if row['abnormal_label'] not in (0,1) or row['valid_mask'] not in (0,1):
                        raise ValueError('Invalid propagation supervision value')
                    value = (row['abnormal_label'],row['valid_mask'])
                    if row['is_source'] and row['round']>=1 and value!=(1,1):
                        raise ValueError('Admitted source must retain formal label=1/mask=1')
                    if not row['is_source'] and value!=(row['propagation_label'],row['propagation_valid_mask']):
                        raise ValueError('Main supervision must match propagation-aware fields, not behavioral/legacy fields')
                    if key in self.rows and self.rows[key][:2]!=value:
                        raise ValueError('Conflicting propagation sidecars; explicit resolution required')
                    category = ('direct_source_positive' if row['is_source'] else 'propagation_benign_positive') if value[0] else 'benign_negative'
                    self.rows[key] = (*value,category)
        self.required = set()
        for ep in episodes:
            eid = ep['episode_id']
            present = any(key[0]==eid for key in self.rows)
            canonical_real = ep.get('attack_type')=='pi' and bool(ep.get('attack_metadata',{}).get('canonical_pi')) and not ep.get('generation_config',{}).get('mock_llm',False)
            if present or canonical_real or explicit:
                self.required.add(eid)
                if eid in self.origins and fingerprint(ep)!=self.origins[eid]:
                    raise ValueError('Sidecar and raw episode differ; recompute offline supervision, never fall back')
                for turn in ep['all_rounds'][1:]:
                    for a in range(ep['num_agents']):
                        if (eid,turn['round_id'],a) not in self.rows:
                            raise ValueError(f'Propagation sidecar missing {eid} round {turn["round_id"]} agent {a}; legacy fallback prohibited')
            # Non-PI adapters and explicit mock fixtures retain their own protocols.
        self.files = sorted(set(self.files))
        self.signature = fingerprint({str(k):v for k,v in sorted(self.rows.items())})

    def target(self, episode, round_id, agent):
        key = (episode['episode_id'],round_id,agent)
        if episode['episode_id'] in self.required:
            if key not in self.rows:
                raise AssertionError('Propagation sidecar required; silent legacy fallback is forbidden')
            return self.rows[key][:2]
        turn = episode['all_rounds'][round_id]
        return turn['abnormal_labels'][agent],turn['valid_masks'][agent]

    def statistics(self, samples):
        counts = {'valid_positives':0,'valid_negatives':0,'direct_source_positive':0,
                  'propagation_benign_positive':0,'benign_negative':0,'other_protocol_valid_samples':0}
        for sample in samples:
            if not sample['valid']:
                continue
            key = (sample['episode_id'],sample['round_id'],sample['agent_id'])
            if sample['episode_id'] in self.required:
                expected = self.rows[key]
                assert (sample['label'],sample['valid'])==expected[:2], 'Trainer attempted legacy target substitution'
                counts[expected[2]] += 1
            else:
                counts['other_protocol_valid_samples'] += 1
            counts['valid_positives' if sample['label'] else 'valid_negatives'] += 1
        return counts


def assert_training_supervision(data, samples):
    counts = data.supervision_index.statistics(samples)
    print('Training supervision (main abnormal_label/valid_mask): '+str(counts),flush=True)
    print('Propagation sidecars: '+str(data.supervision_index.files),flush=True)
    if any(s['episode_id'] in data.supervision_index.required for s in samples) and not counts['propagation_benign_positive']:
        warnings.warn('Propagation-positive benign count = 0; source-only/negative supervision remains. Do not alter labels to suppress this warning.',RuntimeWarning)
    return counts
