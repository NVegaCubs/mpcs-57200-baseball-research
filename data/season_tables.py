from datetime import date
from io import BytesIO
import json
import re
from urllib.parse import urlencode

import pandas as pd

from utils.enums import DatasetSource
from utils.models import Dataset


def season_candidates(scope: str) -> list[Dataset]:
    """Build bounded public season-level acquisition options for the approved scope.

    @params {str} scope: Approved research objective, approach and assumptions.
    @returns {list[Dataset]}: Unverified provider-specific dataset candidates.
    """
    years = sorted({int(year) for year in re.findall(r'\b(?:18|19|20)\d{2}\b', scope)
                    if 1871 <= int(year) <= date.today().year})
    today = date.today()
    latest_complete = today.year if today.month >= 11 else today.year - 1
    end = years[-1] if years else latest_complete
    start = years[0] if years else end - 19
    if len(years) == 1 and re.search(r'\b(since|onward|present|through today)\b', scope, re.I):
        end = max(start, latest_complete)
    if not years:
        recent = re.search(r'\b(?:last|past|most recent)\s+(\d{1,2})\s+(?:years|seasons)\b', scope, re.I)
        if recent:
            start = end - max(1, int(recent.group(1))) + 1
    # Bound network work and disclose any truncated historical span.
    start = max(start, end - 19)
    if start > end:
        return []
    candidates = []
    # Advertise supported provider tables; the research agent selects relevant candidates.
    roles = [('batter', 'hitting'), ('pitcher', 'pitching')]
    for role, group in roles:
        years_mlb = range(max(1871, start), end + 1)
        urls = ['https://statsapi.mlb.com/api/v1/stats?' + urlencode({
            'stats': 'season', 'group': group, 'sportId': 1, 'gameType': 'R',
            'playerPool': 'all', 'season': year, 'limit': 2000}) for year in years_mlb]
        if urls:
            candidates.append(Dataset(name=f'MLB {group} season totals ({start}–{end})',
                source=DatasetSource.MLB, url=urls[0], season_urls=urls, table_format='mlb_season',
                description=f'Regular-season player totals, MLBAM identifiers; requested {start}–{end}. ' +
                ('Pitching totals may include games started, appearances and innings pitched; verify the actual returned fields. ' if role == 'pitcher' else 'Hitting totals may include games and plate appearances; verify the actual returned fields. ') +
                'This is a bounded acquisition option, not a prescribed research scope. Use actual returned columns; inspect coverage and observation uniqueness.'))
        savant_start = max(2015, start)
        if savant_start > end:
            continue
        columns = ('pa,hit,home_run,strikeout,walk,k_percent,bb_percent,xba,xslg,woba,xwoba,'
                   'exit_velocity_avg,launch_angle_avg,barrel_batted_rate,hard_hit_percent,'
                   'whiff_percent,swing_percent,groundballs_percent,flyballs_percent,'
                   'f_strike_percent')
        if role == 'pitcher':
            columns += ',p_era,p_formatted_ip,p_game,xera,velocity,ff_avg_speed,ff_avg_spin,si_avg_speed,si_avg_spin,sl_avg_speed,sl_avg_spin'
        else:
            columns += ',ab,batting_avg,on_base_percent,slg_percent,on_base_plus_slg'
        urls = ['https://baseballsavant.mlb.com/leaderboard/custom?' + urlencode({
            'year': year, 'type': role, 'filter': '', 'min': 1, 'selections': columns,
            'chart': 'false', 'x': 'pa', 'y': 'pa', 'r': 'no', 'chartType': 'beeswarm',
            'sort': 'pa', 'sortDir': 'desc', 'csv': 'true'}) for year in range(savant_start, end + 1)]
        candidates.append(Dataset(name=f'Baseball Savant {role} season metrics ({savant_start}–{end})',
            source=DatasetSource.BASEBALL_SAVANT, url=urls[0], season_urls=urls,
            table_format='savant_season', description=f'Custom Statcast CSV leaderboard, requested '
            f'{savant_start}–{end}, minimum 1 IP/PA as applicable. Requested metrics include '
            'expected stats, contact quality and plate discipline; pitchers also request pitch velocity and spin. '
            'Join to other tables only if required and verified. Actual columns and coverage must be inspected; event-level questions require separate data.'))
    return candidates


def season_frame(body: bytes, table_format: str, year: int) -> pd.DataFrame:
    """Parse a provider response into an explicitly identified player-season table.

    @params {bytes} body: Public provider response.
    @params {str} table_format: Supported provider adapter identifier.
    @params {int} year: Requested season.
    @returns {pd.DataFrame}: Parsed observations with MLBAM IDs and year.
    """
    if table_format == 'mlb_season':
        rows = []
        payload = json.loads(body)
        for block in payload.get('stats', []):
            splits = block.get('splits', [])
            if int(block.get('totalSplits', len(splits))) > len(splits):
                raise ValueError('MLB response truncated; season was not accepted.')
            for split in splits:
                if int(split.get('season', year)) != year:
                    raise ValueError('Unexpected MLB season in response.')
                player_id = split.get('player', {}).get('id')
                if player_id is None:
                    raise ValueError('Missing MLBAM player identifier.')
                stats = split.get('stat', {})
                if not stats:
                    raise ValueError('Missing MLB statistics.')
                rows.append({**stats, 'player_id': player_id, 'year': year,
                             'player_name': split.get('player', {}).get('fullName', ''),
                             'team_id': split.get('team', {}).get('id')})
        frame = pd.DataFrame(rows)
    elif table_format == 'savant_season':
        if body.lstrip().startswith(b'<'):
            raise ValueError('Savant returned HTML instead of CSV.')
        frame = pd.read_csv(BytesIO(body), low_memory=False)
    else:
        raise ValueError('Unsupported season table format.')
    if frame.empty or not {'player_id', 'year'}.issubset(frame.columns) or len(frame.columns) < 4:
        raise ValueError('Missing usable player-season data.')
    if pd.to_numeric(frame['player_id'], errors='coerce').isna().any():
        raise ValueError('Missing or invalid player IDs.')
    if not pd.to_numeric(frame['year'], errors='coerce').eq(year).all():
        raise ValueError('Unexpected season in provider response.')
    return frame

