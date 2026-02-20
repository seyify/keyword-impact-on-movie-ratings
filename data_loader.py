"""
data_loader.py
──────────────
MovieLens zero-shot 분석 결과를 담는 데이터 클래스 모듈.
- MovieLensData : 장르×카테고리 집계 DataFrame + overall 분포 DataFrame 보유
- build_from_rows() : 딕셔너리 rows 리스트에서 직접 생성 (기본값)
- build_from_csv()  : CSV 파일에서 직접 생성 (선택)
"""

from __future__ import annotations

import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

# ──────────────────────────────────────────────
# 기본 카테고리 순서 (시각화에서 공통으로 사용)
# ──────────────────────────────────────────────
DEFAULT_CATEGORY_ORDER = [
    "crime / mystery",
    "romantic",
    "family friendly",
    "fantasy / magical",
    "emotional / heartbreaking",
    "inspiring / uplifting",
    "violent / action",
    "scary / horror",
    "quirky / weird",
    "funny / comedy",
    "thriller / suspense",
    "thought provoking / philosophical",
    "slow / boring",
    "dark / bleak",
]

# ──────────────────────────────────────────────
# 기본 rows 데이터 (하드코딩)
# ──────────────────────────────────────────────
_DEFAULT_ROWS = [
    {"genre": "(no genres listed)", "category": "crime / mystery", "count": 2, "avg_rating": 4.250000},
    {"genre": "(no genres listed)", "category": "romantic", "count": 5, "avg_rating": 4.100000},
    {"genre": "(no genres listed)", "category": "family friendly", "count": 2, "avg_rating": 4.000000},
    {"genre": "(no genres listed)", "category": "fantasy / magical", "count": 2, "avg_rating": 4.000000},
    {"genre": "(no genres listed)", "category": "emotional / heartbreaking", "count": 7, "avg_rating": 3.928571},
    {"genre": "(no genres listed)", "category": "inspiring / uplifting", "count": 5, "avg_rating": 3.900000},
    {"genre": "(no genres listed)", "category": "violent / action", "count": 11, "avg_rating": 3.818182},
    {"genre": "(no genres listed)", "category": "scary / horror", "count": 8, "avg_rating": 3.625000},
    {"genre": "(no genres listed)", "category": "quirky / weird", "count": 36, "avg_rating": 3.611111},
    {"genre": "(no genres listed)", "category": "funny / comedy", "count": 10, "avg_rating": 3.500000},
    {"genre": "(no genres listed)", "category": "thriller / suspense", "count": 1, "avg_rating": 3.500000},
    {"genre": "(no genres listed)", "category": "thought provoking / philosophical", "count": 8, "avg_rating": 3.062500},
    {"genre": "(no genres listed)", "category": "slow / boring", "count": 5, "avg_rating": 2.900000},
    {"genre": "(no genres listed)", "category": "dark / bleak", "count": 13, "avg_rating": 2.423077},
    {"genre": "Action", "category": "inspiring / uplifting", "count": 430, "avg_rating": 3.963953},
    {"genre": "Action", "category": "thought provoking / philosophical", "count": 213, "avg_rating": 3.955399},
    {"genre": "Action", "category": "thriller / suspense", "count": 148, "avg_rating": 3.945946},
    {"genre": "Action", "category": "sci-fi / futuristic", "count": 505, "avg_rating": 3.926733},
    {"genre": "Action", "category": "fantasy / magical", "count": 109, "avg_rating": 3.839450},
    {"genre": "Action", "category": "funny / comedy", "count": 482, "avg_rating": 3.765560},
    {"genre": "Action", "category": "scary / horror", "count": 128, "avg_rating": 3.671875},
    {"genre": "Action", "category": "romantic", "count": 85, "avg_rating": 3.670588},
    {"genre": "Action", "category": "crime / mystery", "count": 72, "avg_rating": 3.618056},
    {"genre": "Action", "category": "violent / action", "count": 995, "avg_rating": 3.613065},
    {"genre": "Action", "category": "quirky / weird", "count": 1011, "avg_rating": 3.483185},
    {"genre": "Action", "category": "family friendly", "count": 37, "avg_rating": 3.364865},
    {"genre": "Action", "category": "dark / bleak", "count": 468, "avg_rating": 3.315171},
    {"genre": "Action", "category": "emotional / heartbreaking", "count": 20, "avg_rating": 3.200000},
    {"genre": "Action", "category": "slow / boring", "count": 134, "avg_rating": 2.369403},
    {"genre": "Adventure", "category": "inspiring / uplifting", "count": 373, "avg_rating": 4.052279},
    {"genre": "Adventure", "category": "emotional / heartbreaking", "count": 38, "avg_rating": 4.026316},
    {"genre": "Adventure", "category": "funny / comedy", "count": 380, "avg_rating": 3.914474},
    {"genre": "Adventure", "category": "sci-fi / futuristic", "count": 397, "avg_rating": 3.880353},
    {"genre": "Adventure", "category": "romantic", "count": 129, "avg_rating": 3.875969},
    {"genre": "Adventure", "category": "fantasy / magical", "count": 243, "avg_rating": 3.855967},
    {"genre": "Adventure", "category": "thriller / suspense", "count": 77, "avg_rating": 3.844156},
    {"genre": "Adventure", "category": "thought provoking / philosophical", "count": 174, "avg_rating": 3.833333},
    {"genre": "Adventure", "category": "family friendly", "count": 80, "avg_rating": 3.718750},
    {"genre": "Adventure", "category": "scary / horror", "count": 67, "avg_rating": 3.619403},
    {"genre": "Adventure", "category": "violent / action", "count": 353, "avg_rating": 3.580737},
    {"genre": "Adventure", "category": "quirky / weird", "count": 861, "avg_rating": 3.563879},
    {"genre": "Adventure", "category": "crime / mystery", "count": 22, "avg_rating": 3.454545},
    {"genre": "Adventure", "category": "dark / bleak", "count": 289, "avg_rating": 3.240484},
    {"genre": "Adventure", "category": "slow / boring", "count": 106, "avg_rating": 2.259434},
    {"genre": "Animation", "category": "thought provoking / philosophical", "count": 52, "avg_rating": 4.250000},
    {"genre": "Animation", "category": "emotional / heartbreaking", "count": 30, "avg_rating": 4.233333},
    {"genre": "Animation", "category": "crime / mystery", "count": 5, "avg_rating": 4.200000},
    {"genre": "Animation", "category": "inspiring / uplifting", "count": 157, "avg_rating": 4.124204},
    {"genre": "Animation", "category": "romantic", "count": 52, "avg_rating": 4.009615},
    {"genre": "Animation", "category": "sci-fi / futuristic", "count": 56, "avg_rating": 3.973214},
    {"genre": "Animation", "category": "fantasy / magical", "count": 148, "avg_rating": 3.918919},
    {"genre": "Animation", "category": "family friendly", "count": 83, "avg_rating": 3.891566},
    {"genre": "Animation", "category": "thriller / suspense", "count": 4, "avg_rating": 3.875000},
    {"genre": "Animation", "category": "funny / comedy", "count": 159, "avg_rating": 3.776730},
    {"genre": "Animation", "category": "quirky / weird", "count": 306, "avg_rating": 3.715686},
    {"genre": "Animation", "category": "scary / horror", "count": 19, "avg_rating": 3.684211},
    {"genre": "Animation", "category": "violent / action", "count": 39, "avg_rating": 3.384615},
    {"genre": "Animation", "category": "dark / bleak", "count": 76, "avg_rating": 3.282895},
    {"genre": "Animation", "category": "slow / boring", "count": 29, "avg_rating": 2.534483},
    {"genre": "Children", "category": "inspiring / uplifting", "count": 140, "avg_rating": 4.039286},
    {"genre": "Children", "category": "emotional / heartbreaking", "count": 20, "avg_rating": 4.025000},
    {"genre": "Children", "category": "sci-fi / futuristic", "count": 34, "avg_rating": 3.926471},
    {"genre": "Children", "category": "thriller / suspense", "count": 6, "avg_rating": 3.833333},
    {"genre": "Children", "category": "fantasy / magical", "count": 146, "avg_rating": 3.801370},
    {"genre": "Children", "category": "funny / comedy", "count": 190, "avg_rating": 3.781579},
    {"genre": "Children", "category": "romantic", "count": 49, "avg_rating": 3.744898},
    {"genre": "Children", "category": "family friendly", "count": 101, "avg_rating": 3.673267},
    {"genre": "Children", "category": "quirky / weird", "count": 247, "avg_rating": 3.548583},
    {"genre": "Children", "category": "thought provoking / philosophical", "count": 48, "avg_rating": 3.520833},
    {"genre": "Children", "category": "scary / horror", "count": 22, "avg_rating": 3.477273},
    {"genre": "Children", "category": "violent / action", "count": 27, "avg_rating": 3.425926},
    {"genre": "Children", "category": "dark / bleak", "count": 36, "avg_rating": 3.055556},
    {"genre": "Children", "category": "crime / mystery", "count": 5, "avg_rating": 2.900000},
    {"genre": "Children", "category": "slow / boring", "count": 23, "avg_rating": 2.652174},
    {"genre": "Comedy", "category": "inspiring / uplifting", "count": 434, "avg_rating": 4.024194},
    {"genre": "Comedy", "category": "emotional / heartbreaking", "count": 68, "avg_rating": 3.882353},
    {"genre": "Comedy", "category": "romantic", "count": 271, "avg_rating": 3.809963},
    {"genre": "Comedy", "category": "funny / comedy", "count": 1663, "avg_rating": 3.802766},
    {"genre": "Comedy", "category": "thought provoking / philosophical", "count": 240, "avg_rating": 3.793750},
    {"genre": "Comedy", "category": "crime / mystery", "count": 51, "avg_rating": 3.686275},
    {"genre": "Comedy", "category": "sci-fi / futuristic", "count": 82, "avg_rating": 3.658537},
    {"genre": "Comedy", "category": "quirky / weird", "count": 1590, "avg_rating": 3.625157},
    {"genre": "Comedy", "category": "fantasy / magical", "count": 119, "avg_rating": 3.617647},
    {"genre": "Comedy", "category": "family friendly", "count": 156, "avg_rating": 3.573718},
    {"genre": "Comedy", "category": "thriller / suspense", "count": 48, "avg_rating": 3.531250},
    {"genre": "Comedy", "category": "scary / horror", "count": 134, "avg_rating": 3.488806},
    {"genre": "Comedy", "category": "violent / action", "count": 295, "avg_rating": 3.437288},
    {"genre": "Comedy", "category": "dark / bleak", "count": 334, "avg_rating": 3.121257},
    {"genre": "Comedy", "category": "slow / boring", "count": 117, "avg_rating": 2.123932},
    {"genre": "Crime", "category": "scary / horror", "count": 93, "avg_rating": 4.247312},
    {"genre": "Crime", "category": "thriller / suspense", "count": 121, "avg_rating": 4.223140},
    {"genre": "Crime", "category": "inspiring / uplifting", "count": 270, "avg_rating": 4.142593},
    {"genre": "Crime", "category": "thought provoking / philosophical", "count": 180, "avg_rating": 4.113889},
    {"genre": "Crime", "category": "emotional / heartbreaking", "count": 23, "avg_rating": 4.065217},
    {"genre": "Crime", "category": "crime / mystery", "count": 173, "avg_rating": 3.968208},
    {"genre": "Crime", "category": "funny / comedy", "count": 387, "avg_rating": 3.932817},
    {"genre": "Crime", "category": "family friendly", "count": 12, "avg_rating": 3.875000},
    {"genre": "Crime", "category": "violent / action", "count": 565, "avg_rating": 3.847788},
    {"genre": "Crime", "category": "romantic", "count": 37, "avg_rating": 3.824324},
    {"genre": "Crime", "category": "quirky / weird", "count": 781, "avg_rating": 3.797055},
    {"genre": "Crime", "category": "fantasy / magical", "count": 7, "avg_rating": 3.785714},
    {"genre": "Crime", "category": "sci-fi / futuristic", "count": 48, "avg_rating": 3.770833},
    {"genre": "Crime", "category": "dark / bleak", "count": 286, "avg_rating": 3.690559},
    {"genre": "Crime", "category": "slow / boring", "count": 52, "avg_rating": 2.134615},
    {"genre": "Documentary", "category": "family friendly", "count": 6, "avg_rating": 4.333333},
    {"genre": "Documentary", "category": "emotional / heartbreaking", "count": 2, "avg_rating": 4.250000},
    {"genre": "Documentary", "category": "thriller / suspense", "count": 2, "avg_rating": 4.250000},
    {"genre": "Documentary", "category": "sci-fi / futuristic", "count": 8, "avg_rating": 4.187500},
    {"genre": "Documentary", "category": "scary / horror", "count": 3, "avg_rating": 4.166667},
    {"genre": "Documentary", "category": "inspiring / uplifting", "count": 74, "avg_rating": 4.141892},
    {"genre": "Documentary", "category": "thought provoking / philosophical", "count": 57, "avg_rating": 4.087719},
    {"genre": "Documentary", "category": "violent / action", "count": 42, "avg_rating": 3.964286},
    {"genre": "Documentary", "category": "romantic", "count": 10, "avg_rating": 3.950000},
    {"genre": "Documentary", "category": "funny / comedy", "count": 13, "avg_rating": 3.846154},
    {"genre": "Documentary", "category": "dark / bleak", "count": 35, "avg_rating": 3.800000},
    {"genre": "Documentary", "category": "quirky / weird", "count": 163, "avg_rating": 3.576687},
    {"genre": "Documentary", "category": "crime / mystery", "count": 8, "avg_rating": 3.375000},
    {"genre": "Documentary", "category": "fantasy / magical", "count": 3, "avg_rating": 3.333333},
    {"genre": "Documentary", "category": "slow / boring", "count": 5, "avg_rating": 1.800000},
    {"genre": "Drama", "category": "thriller / suspense", "count": 293, "avg_rating": 4.165529},
    {"genre": "Drama", "category": "inspiring / uplifting", "count": 1112, "avg_rating": 4.147482},
    {"genre": "Drama", "category": "thought provoking / philosophical", "count": 834, "avg_rating": 4.035971},
    {"genre": "Drama", "category": "emotional / heartbreaking", "count": 293, "avg_rating": 4.035836},
    {"genre": "Drama", "category": "romantic", "count": 528, "avg_rating": 3.999053},
    {"genre": "Drama", "category": "funny / comedy", "count": 599, "avg_rating": 3.998331},
    {"genre": "Drama", "category": "fantasy / magical", "count": 117, "avg_rating": 3.948718},
    {"genre": "Drama", "category": "scary / horror", "count": 308, "avg_rating": 3.884740},
    {"genre": "Drama", "category": "sci-fi / futuristic", "count": 216, "avg_rating": 3.881944},
    {"genre": "Drama", "category": "crime / mystery", "count": 207, "avg_rating": 3.850242},
    {"genre": "Drama", "category": "family friendly", "count": 133, "avg_rating": 3.804511},
    {"genre": "Drama", "category": "violent / action", "count": 1008, "avg_rating": 3.758433},
    {"genre": "Drama", "category": "quirky / weird", "count": 2501, "avg_rating": 3.736705},
    {"genre": "Drama", "category": "dark / bleak", "count": 915, "avg_rating": 3.614754},
    {"genre": "Drama", "category": "slow / boring", "count": 229, "avg_rating": 2.395197},
    {"genre": "Fantasy", "category": "inspiring / uplifting", "count": 206, "avg_rating": 4.026699},
    {"genre": "Fantasy", "category": "emotional / heartbreaking", "count": 32, "avg_rating": 4.015625},
    {"genre": "Fantasy", "category": "thought provoking / philosophical", "count": 101, "avg_rating": 4.004950},
    {"genre": "Fantasy", "category": "fantasy / magical", "count": 282, "avg_rating": 3.895390},
    {"genre": "Fantasy", "category": "romantic", "count": 148, "avg_rating": 3.895270},
    {"genre": "Fantasy", "category": "thriller / suspense", "count": 10, "avg_rating": 3.850000},
    {"genre": "Fantasy", "category": "crime / mystery", "count": 3, "avg_rating": 3.833333},
    {"genre": "Fantasy", "category": "funny / comedy", "count": 236, "avg_rating": 3.783898},
    {"genre": "Fantasy", "category": "sci-fi / futuristic", "count": 49, "avg_rating": 3.693878},
    {"genre": "Fantasy", "category": "family friendly", "count": 71, "avg_rating": 3.676056},
    {"genre": "Fantasy", "category": "quirky / weird", "count": 577, "avg_rating": 3.674177},
    {"genre": "Fantasy", "category": "violent / action", "count": 140, "avg_rating": 3.382143},
    {"genre": "Fantasy", "category": "scary / horror", "count": 87, "avg_rating": 3.316092},
    {"genre": "Fantasy", "category": "dark / bleak", "count": 130, "avg_rating": 3.123077},
    {"genre": "Fantasy", "category": "slow / boring", "count": 59, "avg_rating": 2.330508},
    {"genre": "Film-Noir", "category": "romantic", "count": 2, "avg_rating": 4.750000},
    {"genre": "Film-Noir", "category": "thriller / suspense", "count": 11, "avg_rating": 4.500000},
    {"genre": "Film-Noir", "category": "inspiring / uplifting", "count": 19, "avg_rating": 4.184211},
    {"genre": "Film-Noir", "category": "crime / mystery", "count": 41, "avg_rating": 4.182927},
    {"genre": "Film-Noir", "category": "thought provoking / philosophical", "count": 16, "avg_rating": 4.062500},
    {"genre": "Film-Noir", "category": "dark / bleak", "count": 36, "avg_rating": 4.013889},
    {"genre": "Film-Noir", "category": "family friendly", "count": 2, "avg_rating": 4.000000},
    {"genre": "Film-Noir", "category": "fantasy / magical", "count": 1, "avg_rating": 4.000000},
    {"genre": "Film-Noir", "category": "scary / horror", "count": 4, "avg_rating": 4.000000},
    {"genre": "Film-Noir", "category": "sci-fi / futuristic", "count": 2, "avg_rating": 4.000000},
    {"genre": "Film-Noir", "category": "quirky / weird", "count": 62, "avg_rating": 3.854839},
    {"genre": "Film-Noir", "category": "funny / comedy", "count": 10, "avg_rating": 3.850000},
    {"genre": "Film-Noir", "category": "violent / action", "count": 23, "avg_rating": 3.804348},
    {"genre": "Film-Noir", "category": "slow / boring", "count": 4, "avg_rating": 2.250000},
    {"genre": "Film-Noir", "category": "emotional / heartbreaking", "count": 1, "avg_rating": 1.000000},
    {"genre": "Horror", "category": "thriller / suspense", "count": 79, "avg_rating": 3.943038},
    {"genre": "Horror", "category": "inspiring / uplifting", "count": 68, "avg_rating": 3.764706},
    {"genre": "Horror", "category": "sci-fi / futuristic", "count": 53, "avg_rating": 3.764151},
    {"genre": "Horror", "category": "thought provoking / philosophical", "count": 83, "avg_rating": 3.692771},
    {"genre": "Horror", "category": "romantic", "count": 13, "avg_rating": 3.692308},
    {"genre": "Horror", "category": "crime / mystery", "count": 25, "avg_rating": 3.680000},
    {"genre": "Horror", "category": "funny / comedy", "count": 113, "avg_rating": 3.637168},
    {"genre": "Horror", "category": "family friendly", "count": 11, "avg_rating": 3.590909},
    {"genre": "Horror", "category": "scary / horror", "count": 644, "avg_rating": 3.510093},
    {"genre": "Horror", "category": "fantasy / magical", "count": 24, "avg_rating": 3.458333},
    {"genre": "Horror", "category": "emotional / heartbreaking", "count": 8, "avg_rating": 3.437500},
    {"genre": "Horror", "category": "quirky / weird", "count": 423, "avg_rating": 3.433806},
    {"genre": "Horror", "category": "dark / bleak", "count": 251, "avg_rating": 3.235060},
    {"genre": "Horror", "category": "violent / action", "count": 226, "avg_rating": 3.168142},
    {"genre": "Horror", "category": "slow / boring", "count": 44, "avg_rating": 1.943182},
    {"genre": "IMAX", "category": "emotional / heartbreaking", "count": 1, "avg_rating": 4.500000},
    {"genre": "IMAX", "category": "thriller / suspense", "count": 27, "avg_rating": 4.166667},
    {"genre": "IMAX", "category": "inspiring / uplifting", "count": 86, "avg_rating": 4.093023},
    {"genre": "IMAX", "category": "thought provoking / philosophical", "count": 75, "avg_rating": 4.053333},
    {"genre": "IMAX", "category": "sci-fi / futuristic", "count": 126, "avg_rating": 3.900794},
    {"genre": "IMAX", "category": "fantasy / magical", "count": 67, "avg_rating": 3.820896},
    {"genre": "IMAX", "category": "family friendly", "count": 17, "avg_rating": 3.794118},
    {"genre": "IMAX", "category": "funny / comedy", "count": 65, "avg_rating": 3.700000},
    {"genre": "IMAX", "category": "romantic", "count": 21, "avg_rating": 3.690476},
    {"genre": "IMAX", "category": "dark / bleak", "count": 104, "avg_rating": 3.567308},
    {"genre": "IMAX", "category": "violent / action", "count": 94, "avg_rating": 3.553191},
    {"genre": "IMAX", "category": "scary / horror", "count": 19, "avg_rating": 3.526316},
    {"genre": "IMAX", "category": "crime / mystery", "count": 1, "avg_rating": 3.500000},
    {"genre": "IMAX", "category": "quirky / weird", "count": 168, "avg_rating": 3.425595},
    {"genre": "IMAX", "category": "slow / boring", "count": 36, "avg_rating": 2.277778},
    {"genre": "Musical", "category": "thriller / suspense", "count": 1, "avg_rating": 5.000000},
    {"genre": "Musical", "category": "scary / horror", "count": 4, "avg_rating": 4.375000},
    {"genre": "Musical", "category": "inspiring / uplifting", "count": 92, "avg_rating": 4.032609},
    {"genre": "Musical", "category": "violent / action", "count": 19, "avg_rating": 4.000000},
    {"genre": "Musical", "category": "family friendly", "count": 28, "avg_rating": 3.892857},
    {"genre": "Musical", "category": "quirky / weird", "count": 130, "avg_rating": 3.842308},
    {"genre": "Musical", "category": "funny / comedy", "count": 73, "avg_rating": 3.808219},
    {"genre": "Musical", "category": "fantasy / magical", "count": 55, "avg_rating": 3.800000},
    {"genre": "Musical", "category": "romantic", "count": 23, "avg_rating": 3.717391},
    {"genre": "Musical", "category": "emotional / heartbreaking", "count": 1, "avg_rating": 3.500000},
    {"genre": "Musical", "category": "thought provoking / philosophical", "count": 18, "avg_rating": 3.500000},
    {"genre": "Musical", "category": "sci-fi / futuristic", "count": 3, "avg_rating": 3.333333},
    {"genre": "Musical", "category": "crime / mystery", "count": 1, "avg_rating": 3.000000},
    {"genre": "Musical", "category": "dark / bleak", "count": 19, "avg_rating": 2.921053},
    {"genre": "Musical", "category": "slow / boring", "count": 13, "avg_rating": 2.461538},
    {"genre": "Mystery", "category": "romantic", "count": 32, "avg_rating": 4.187500},
    {"genre": "Mystery", "category": "thriller / suspense", "count": 136, "avg_rating": 4.161765},
    {"genre": "Mystery", "category": "inspiring / uplifting", "count": 139, "avg_rating": 4.071942},
    {"genre": "Mystery", "category": "thought provoking / philosophical", "count": 178, "avg_rating": 3.997191},
    {"genre": "Mystery", "category": "fantasy / magical", "count": 28, "avg_rating": 3.946429},
    {"genre": "Mystery", "category": "emotional / heartbreaking", "count": 19, "avg_rating": 3.921053},
    {"genre": "Mystery", "category": "sci-fi / futuristic", "count": 55, "avg_rating": 3.909091},
    {"genre": "Mystery", "category": "crime / mystery", "count": 106, "avg_rating": 3.905660},
    {"genre": "Mystery", "category": "scary / horror", "count": 181, "avg_rating": 3.820442},
    {"genre": "Mystery", "category": "funny / comedy", "count": 95, "avg_rating": 3.815789},
    {"genre": "Mystery", "category": "quirky / weird", "count": 494, "avg_rating": 3.815789},
    {"genre": "Mystery", "category": "violent / action", "count": 159, "avg_rating": 3.622642},
    {"genre": "Mystery", "category": "dark / bleak", "count": 173, "avg_rating": 3.401734},
    {"genre": "Mystery", "category": "family friendly", "count": 10, "avg_rating": 3.350000},
    {"genre": "Mystery", "category": "slow / boring", "count": 41, "avg_rating": 2.341463},
    {"genre": "Romance", "category": "fantasy / magical", "count": 84, "avg_rating": 4.053571},
    {"genre": "Romance", "category": "thought provoking / philosophical", "count": 203, "avg_rating": 4.049261},
    {"genre": "Romance", "category": "thriller / suspense", "count": 28, "avg_rating": 4.000000},
    {"genre": "Romance", "category": "crime / mystery", "count": 22, "avg_rating": 3.977273},
    {"genre": "Romance", "category": "inspiring / uplifting", "count": 316, "avg_rating": 3.974684},
    {"genre": "Romance", "category": "romantic", "count": 454, "avg_rating": 3.850220},
    {"genre": "Romance", "category": "sci-fi / futuristic", "count": 59, "avg_rating": 3.847458},
    {"genre": "Romance", "category": "emotional / heartbreaking", "count": 98, "avg_rating": 3.836735},
    {"genre": "Romance", "category": "funny / comedy", "count": 397, "avg_rating": 3.798489},
    {"genre": "Romance", "category": "family friendly", "count": 55, "avg_rating": 3.636364},
    {"genre": "Romance", "category": "quirky / weird", "count": 802, "avg_rating": 3.605362},
    {"genre": "Romance", "category": "violent / action", "count": 111, "avg_rating": 3.509009},
    {"genre": "Romance", "category": "dark / bleak", "count": 181, "avg_rating": 3.364641},
    {"genre": "Romance", "category": "scary / horror", "count": 29, "avg_rating": 3.137931},
    {"genre": "Romance", "category": "slow / boring", "count": 66, "avg_rating": 2.378788},
    {"genre": "Sci-Fi", "category": "thought provoking / philosophical", "count": 313, "avg_rating": 4.121406},
    {"genre": "Sci-Fi", "category": "inspiring / uplifting", "count": 290, "avg_rating": 4.008621},
    {"genre": "Sci-Fi", "category": "thriller / suspense", "count": 80, "avg_rating": 3.912500},
    {"genre": "Sci-Fi", "category": "sci-fi / futuristic", "count": 746, "avg_rating": 3.900804},
    {"genre": "Sci-Fi", "category": "fantasy / magical", "count": 47, "avg_rating": 3.851064},
    {"genre": "Sci-Fi", "category": "crime / mystery", "count": 7, "avg_rating": 3.714286},
    {"genre": "Sci-Fi", "category": "funny / comedy", "count": 234, "avg_rating": 3.688034},
    {"genre": "Sci-Fi", "category": "family friendly", "count": 31, "avg_rating": 3.661290},
    {"genre": "Sci-Fi", "category": "romantic", "count": 55, "avg_rating": 3.609091},
    {"genre": "Sci-Fi", "category": "violent / action", "count": 314, "avg_rating": 3.557325},
    {"genre": "Sci-Fi", "category": "quirky / weird", "count": 822, "avg_rating": 3.517640},
    {"genre": "Sci-Fi", "category": "scary / horror", "count": 165, "avg_rating": 3.454545},
    {"genre": "Sci-Fi", "category": "emotional / heartbreaking", "count": 13, "avg_rating": 3.423077},
    {"genre": "Sci-Fi", "category": "dark / bleak", "count": 553, "avg_rating": 3.349910},
    {"genre": "Sci-Fi", "category": "slow / boring", "count": 119, "avg_rating": 2.424370},
    {"genre": "Thriller", "category": "thought provoking / philosophical", "count": 361, "avg_rating": 4.121884},
    {"genre": "Thriller", "category": "thriller / suspense", "count": 331, "avg_rating": 4.070997},
    {"genre": "Thriller", "category": "inspiring / uplifting", "count": 316, "avg_rating": 3.935127},
    {"genre": "Thriller", "category": "funny / comedy", "count": 269, "avg_rating": 3.814126},
    {"genre": "Thriller", "category": "sci-fi / futuristic", "count": 248, "avg_rating": 3.792339},
    {"genre": "Thriller", "category": "crime / mystery", "count": 217, "avg_rating": 3.783410},
    {"genre": "Thriller", "category": "emotional / heartbreaking", "count": 30, "avg_rating": 3.783333},
    {"genre": "Thriller", "category": "romantic", "count": 51, "avg_rating": 3.764706},
    {"genre": "Thriller", "category": "scary / horror", "count": 462, "avg_rating": 3.674242},
    {"genre": "Thriller", "category": "quirky / weird", "count": 1379, "avg_rating": 3.653372},
    {"genre": "Thriller", "category": "violent / action", "count": 895, "avg_rating": 3.630726},
    {"genre": "Thriller", "category": "fantasy / magical", "count": 49, "avg_rating": 3.591837},
    {"genre": "Thriller", "category": "dark / bleak", "count": 616, "avg_rating": 3.488636},
    {"genre": "Thriller", "category": "family friendly", "count": 24, "avg_rating": 3.270833},
    {"genre": "Thriller", "category": "slow / boring", "count": 127, "avg_rating": 2.287402},
    {"genre": "War", "category": "thought provoking / philosophical", "count": 55, "avg_rating": 4.245455},
    {"genre": "War", "category": "inspiring / uplifting", "count": 100, "avg_rating": 4.140000},
    {"genre": "War", "category": "emotional / heartbreaking", "count": 24, "avg_rating": 4.062500},
    {"genre": "War", "category": "family friendly", "count": 2, "avg_rating": 4.000000},
    {"genre": "War", "category": "fantasy / magical", "count": 2, "avg_rating": 4.000000},
    {"genre": "War", "category": "romantic", "count": 30, "avg_rating": 4.000000},
    {"genre": "War", "category": "funny / comedy", "count": 61, "avg_rating": 3.983607},
    {"genre": "War", "category": "scary / horror", "count": 23, "avg_rating": 3.978261},
    {"genre": "War", "category": "violent / action", "count": 247, "avg_rating": 3.886640},
    {"genre": "War", "category": "thriller / suspense", "count": 17, "avg_rating": 3.705882},
    {"genre": "War", "category": "crime / mystery", "count": 6, "avg_rating": 3.666667},
    {"genre": "War", "category": "quirky / weird", "count": 161, "avg_rating": 3.624224},
    {"genre": "War", "category": "dark / bleak", "count": 80, "avg_rating": 3.581250},
    {"genre": "War", "category": "sci-fi / futuristic", "count": 10, "avg_rating": 3.450000},
    {"genre": "War", "category": "slow / boring", "count": 18, "avg_rating": 2.666667},
    {"genre": "Western", "category": "funny / comedy", "count": 23, "avg_rating": 4.086957},
    {"genre": "Western", "category": "crime / mystery", "count": 1, "avg_rating": 4.000000},
    {"genre": "Western", "category": "inspiring / uplifting", "count": 18, "avg_rating": 3.861111},
    {"genre": "Western", "category": "romantic", "count": 3, "avg_rating": 3.833333},
    {"genre": "Western", "category": "dark / bleak", "count": 15, "avg_rating": 3.733333},
    {"genre": "Western", "category": "violent / action", "count": 57, "avg_rating": 3.666667},
    {"genre": "Western", "category": "quirky / weird", "count": 64, "avg_rating": 3.617188},
    {"genre": "Western", "category": "family friendly", "count": 1, "avg_rating": 3.500000},
    {"genre": "Western", "category": "sci-fi / futuristic", "count": 8, "avg_rating": 3.500000},
    {"genre": "Western", "category": "thriller / suspense", "count": 6, "avg_rating": 3.500000},
    {"genre": "Western", "category": "thought provoking / philosophical", "count": 8, "avg_rating": 3.312500},
    {"genre": "Western", "category": "emotional / heartbreaking", "count": 1, "avg_rating": 3.000000},
    {"genre": "Western", "category": "slow / boring", "count": 11, "avg_rating": 2.954545},
    {"genre": "Western", "category": "scary / horror", "count": 4, "avg_rating": 2.875000},
    {"genre": "Western", "category": "fantasy / magical", "count": 1, "avg_rating": 1.000000},
]

_DEFAULT_OVERALL_ROWS = [
    {"category": "quirky / weird",                   "count": 12578, "avg_rating": 3.641199},
    {"category": "violent / action",                 "count":  5620, "avg_rating": 3.639947},
    {"category": "funny / comedy",                   "count":  5459, "avg_rating": 3.829456},
    {"category": "inspiring / uplifting",            "count":  4645, "avg_rating": 4.054144},
    {"category": "dark / bleak",                     "count":  4610, "avg_rating": 3.416052},
    {"category": "thought provoking / philosophical", "count": 3217, "avg_rating": 4.006372},
    {"category": "sci-fi / futuristic",              "count":  2705, "avg_rating": 3.873383},
    {"category": "scary / horror",                   "count":  2404, "avg_rating": 3.644759},
    {"category": "romantic",                         "count":  1998, "avg_rating": 3.879129},
    {"category": "fantasy / magical",                "count":  1534, "avg_rating": 3.842894},
    {"category": "thriller / suspense",              "count":  1426, "avg_rating": 4.046985},
    {"category": "slow / boring",                    "count":  1238, "avg_rating": 2.327544},
    {"category": "crime / mystery",                  "count":   975, "avg_rating": 3.830769},
    {"category": "family friendly",                  "count":   862, "avg_rating": 3.687935},
    {"category": "emotional / heartbreaking",        "count":   729, "avg_rating": 3.943073},
]


# ──────────────────────────────────────────────
# 메인 데이터 클래스
# ──────────────────────────────────────────────
@dataclass
class MovieLensData:
    """
    장르×카테고리 집계 결과를 보유하는 컨테이너.

    Attributes
    ----------
    df : pd.DataFrame
        columns: genre, category, count, avg_rating, pct_in_genre
    overall_df : pd.DataFrame
        columns: category, count, avg_rating, pct_total
    genres : list[str]
        정렬된 고유 장르 리스트
    category_order : list[str]
        시각화에 사용할 카테고리 순서
    color_map : dict[str, tuple]
        genre → matplotlib RGBA color
    """
    df: pd.DataFrame
    overall_df: pd.DataFrame
    genres: list = field(default_factory=list)
    category_order: list = field(default_factory=list)
    color_map: dict = field(default_factory=dict)

    # ── 팩토리 메서드들 ───────────────────────

    @classmethod
    def build_from_rows(
        cls,
        rows: Optional[list] = None,
        overall_rows: Optional[list] = None,
        category_order: Optional[list] = None,
        cmap_name: str = "tab20",
    ) -> "MovieLensData":
        """
        딕셔너리 rows 리스트에서 MovieLensData를 생성합니다.
        rows / overall_rows 를 생략하면 내장 기본값을 사용합니다.
        """
        import matplotlib.pyplot as plt

        rows = rows or _DEFAULT_ROWS
        overall_rows = overall_rows or _DEFAULT_OVERALL_ROWS

        # ── genre×category 집계 df ──
        df = pd.DataFrame(rows)
        if "pct_in_genre" not in df.columns:
            df["pct_in_genre"] = (
                df["count"]
                / df.groupby("genre")["count"].transform("sum")
                * 100
            ).round(2)

        # ── overall df ──
        overall_df = pd.DataFrame(overall_rows)
        if "pct_total" not in overall_df.columns:
            overall_df["pct_total"] = (
                overall_df["count"] / overall_df["count"].sum() * 100
            ).round(2)

        # ── 카테고리 순서 ──
        cat_order = category_order or DEFAULT_CATEGORY_ORDER
        existing_cats = set(df["category"])
        cat_order = [c for c in cat_order if c in existing_cats]

        # ── 장르 & 색상 매핑 ──
        genres = sorted(df["genre"].unique().tolist())
        cmap = plt.get_cmap(cmap_name)
        color_map = {g: cmap(i % 20) for i, g in enumerate(genres)}

        return cls(
            df=df,
            overall_df=overall_df,
            genres=genres,
            category_order=cat_order,
            color_map=color_map,
        )

    @classmethod
    def build_from_csv(
        cls,
        genre_csv: str,
        overall_csv: Optional[str] = None,
        category_order: Optional[list] = None,
        cmap_name: str = "tab20",
    ) -> "MovieLensData":
        """
        CSV 파일에서 MovieLensData를 생성합니다.
        genre_csv : genre, category, count, avg_rating 컬럼을 가진 CSV 경로
        overall_csv : category, count, avg_rating 컬럼을 가진 CSV 경로 (선택)
        """
        df = pd.read_csv(genre_csv)
        overall_df = pd.read_csv(overall_csv) if overall_csv else pd.DataFrame(
            columns=["category", "count", "avg_rating"]
        )
        rows = df.to_dict("records")
        overall_rows = overall_df.to_dict("records")
        return cls.build_from_rows(rows, overall_rows, category_order, cmap_name)

    # ── 편의 메서드 ───────────────────────────

    def get_genre_sub(self, genre: str) -> pd.DataFrame:
        """특정 장르의 데이터를 category_order 순으로 정렬해 반환합니다."""
        sub = self.df[self.df["genre"] == genre].copy()
        sub["category"] = pd.Categorical(
            sub["category"], categories=self.category_order, ordered=True
        )
        return sub.sort_values("category")

    def category_stats(self) -> pd.DataFrame:
        """category별 avg_rating 의 μ, σ 를 반환합니다."""
        import numpy as np
        stats = (
            self.df.groupby("category")["avg_rating"]
            .agg(mu="mean", sigma=lambda x: x.std(ddof=1))
            .reindex(self.category_order)
            .reset_index()
        )
        stats["sigma"] = stats["sigma"].fillna(0.0)
        return stats
