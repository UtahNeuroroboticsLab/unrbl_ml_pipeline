# Performance readout: mamba_decoder_20261112T165458461661Z_e1f7cbd7

## Data

- Selected recordings: 74 of 79 matched
- Quality threshold (beta): 0.2
- Split method: split_by_detected_trial_deadzone
- Random seed: 42
- Recording date range: unbounded to unbounded

| Split | Unique recordings | Segments | Windows/samples |
|---|---|---|---|
| train | 74 | 969 | 217346 |
| val | 55 | 209 | 52166 |
| test | 49 | 211 | 48848 |

Segments are split trial/recording chunks. Recording counts can overlap across trial-level splits.

Timing: 51 selected recordings use sample-order proxy timestamps at 992.0 timestamp units/sample.
Rows are assumed consecutive and regularly sampled. Internal acquisition gaps cannot be detected for those recordings; file/trial and split boundaries remain isolated.

Window size: 10 samples. Prediction lag: 1 samples.

## Mamba training contract

- State mode: carry
- State resets: recording, split segment, nonpositive timestamp or gap > 1.5 nominal intervals; every epoch/evaluation.
- Objective: mse_pinn_jacobian (consecutive samples, timestamps, trial boundaries and second-order gradients)
- Best epoch: 292; full regularization active: True
- Resume source: none
- Input: raw feature columns, chronological oldest-first windows; selection is embedded.

### Fitted preprocessing

```json
{
  "timing": {
    "allow_missing_timestamps": true,
    "proxy_interval": 992.0,
    "interval_source": "median_of_recording_medians",
    "donors": [
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Rotation_KDFs32/trainKDF_20260515-134603.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Rotation_KDFs32/trainKDF_20260517-083301.kdf",
        "median_interval": 990.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260724-163209.kdf",
        "median_interval": 990.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260724-163754.kdf",
        "median_interval": 990.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260728-210948.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260815-104043.kdf",
        "median_interval": 990.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260831-073909.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/hook_KDFs32/trainKDF_20260630-194214.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/hook_KDFs32/trainKDF_20260728-212215.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/hook_KDFs32/trainKDF_20260728-212222.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/hook_KDFs32/trainKDF_20260728-212231.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individualLong_KDFs32/trainKDF_20260908-095251.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf",
        "median_interval": 990.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260920-121408.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/individualKDFs_trainKDF_20260920-132526.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260515-131331.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260728-205908.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260815-112828.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260831-071603.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260906-065057.kdf",
        "median_interval": 990.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260906-085831.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260906-091724.kdf",
        "median_interval": 992.0
      },
      {
        "path": "/home/leonardo/unrbl_ml_pipeline/data/training_data/thumbOpp_KDFs32/trainKDF_20260908-100546.kdf",
        "median_interval": 992.0
      }
    ],
    "sample_order_files": [
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/Pinch_KDFs32/trainKDF_20260731-125941.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/Pinch_KDFs32/trainKDF_20260807-135351.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/Pinch_KDFs32/trainKDF_20260816-142103.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_FlexExt_KDFs32/trainKDF_20260802-094239.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_FlexExt_KDFs32/trainKDF_20260807-132403.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_FlexExt_KDFs32/trainKDF_20260816-134047.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_KeyGrip_KDFs32/trainKDF_20260807-133027.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_KeyGrip_KDFs32/trainKDF_20260816-134702.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_KeyGrip_KDFs32/trainKDF_20260816-135341.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260731-121045.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260731-121406.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260731-121432.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260731-122234.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260731-123346.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260804-220719.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Pinch_KDFs32/trainKDF_20260816-132402.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Rotation_KDFs32/trainKDF_20260731-124114.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Rotation_KDFs32/trainKDF_20260804-221430.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Rotation_KDFs32/trainKDF_20260804-222140.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_Rotation_KDFs32/trainKDF_20260816-133424.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260629-204718.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260630-190040.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260712-104433.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260722-210559.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260731-125046.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260807-140545.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/combo_flatPalmThumb_KDFs32/trainKDF_20260816-143446.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/hook_KDFs32/trainKDF_20260630-061710.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/hook_KDFs32/trainKDF_20260807-140031.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/hook_KDFs32/trainKDF_20260816-142833.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260703-063222.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260801-104244.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260802-092155.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260802-093306.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260807-133724.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260816-140049.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260629-190716.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260629-192652.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260629-192714.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260630-191246.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260731-120037.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260801-103458.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260804-215902.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/individual_KDFs32/trainKDF_20260816-130817.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/thumbOpp_KDFs32/trainKDF_20260911-113413.kdf",
      "/home/leonardo/unrbl_ml_pipeline/data/training_data/thumbOpp_KDFs32/trainKDF_20260911-114031.kdf"
    ],
    "assumption": "Proxy timestamps assume consecutive regularly sampled rows; file/trial boundaries still reset state."
  },
  "alignment": {
    "lag": 12,
    "scores": {
      "-20": 0.2434844745301973,
      "-19": 0.24415069044925516,
      "-18": 0.24479863242880515,
      "-17": 0.2454280764387833,
      "-16": 0.24603320828859174,
      "-15": 0.24656955655775215,
      "-14": 0.24707686105251261,
      "-13": 0.24755439243976401,
      "-12": 0.24799898154891398,
      "-11": 0.24841114438424716,
      "-10": 0.24877330685709192,
      "-9": 0.2491090606975121,
      "-8": 0.24939417935016378,
      "-7": 0.2496402818451516,
      "-6": 0.24985948732519137,
      "-5": 0.25003419213109235,
      "-4": 0.2501590865825359,
      "-3": 0.2502383359650553,
      "-2": 0.2502711266838689,
      "-1": 0.25025551887222086,
      "0": 0.25019043964297194,
      "1": 0.2505416954041599,
      "2": 0.25085759073735187,
      "3": 0.2511408292561764,
      "4": 0.25139544048692897,
      "5": 0.2516177853732613,
      "6": 0.25181291887910673,
      "7": 0.25198326980742564,
      "8": 0.2521232404413941,
      "9": 0.2522325366856912,
      "10": 0.25231862715313264,
      "11": 0.252378641715942,
      "12": 0.25240672190203123,
      "13": 0.25240498987557325,
      "14": 0.25238065065199033,
      "15": 0.2523431082519512,
      "16": 0.2522597323774511,
      "17": 0.2521496262604939,
      "18": 0.25201092257291124,
      "19": 0.25184176295774496,
      "20": 0.2516413445363445
    },
    "train_only": true,
    "excluded_samples": {
      "train": 11628,
      "val": 2508,
      "test": 2532
    },
    "effective_target_offset": 13
  },
  "trial_alignment": {
    "settings": {
      "feature_indices": "emg",
      "max_residual_lag_samples": 10,
      "baseline_samples": 10,
      "threshold_multiplier": 3.0,
      "min_active_samples": 3
    },
    "train_only": true,
    "counts": {
      "corrected": 301,
      "unchanged": 9,
      "fallback": 600,
      "background": 59
    },
    "onset_units": "segment samples after global alignment, before residual cropping",
    "offset_convention": "global_lag - residual_shift + prediction_lag_samples",
    "trial_record_count": 910
  },
  "feature_selection": {
    "indices": [
      31,
      36,
      39,
      40,
      41,
      63,
      65,
      69,
      70,
      72,
      84,
      93,
      97,
      98,
      104,
      118,
      120,
      124,
      125,
      128,
      148,
      149,
      154,
      171,
      199,
      200,
      201,
      202,
      206,
      222,
      265,
      268,
      269,
      270,
      272,
      288,
      291,
      311,
      325,
      326,
      328,
      329,
      343,
      345,
      346,
      361,
      362,
      391
    ],
    "scores": [
      0.5668740259960345,
      0.48090984182261937,
      0.3791244186985514,
      0.33919253256729326,
      0.2797580393244689,
      0.20651101985859047,
      0.17535934708281756,
      0.18250319266487075,
      0.1759072539494906,
      0.17959112269361072,
      0.1310173721481805,
      0.12501067967646853,
      0.1243134133349348,
      0.11380082966095964,
      0.10650330030024245,
      0.10657024916858884,
      0.09762018729210376,
      0.10328197539793307,
      0.1024404028348315,
      0.08562904595360796,
      0.09172389071787294,
      0.09019547837020779,
      0.09273087747073011,
      0.11440312570838158,
      0.08358785297877948,
      0.08539194664284508,
      0.11370470101505536,
      0.09737376112152227,
      0.08788293509093849,
      0.08637856715604263,
      0.06853960938060005,
      0.06509446882633425,
      0.06241187440854502,
      0.07069250700420548,
      0.061120519138712415,
      0.06325460102523901,
      0.061569010447738555,
      0.06151081789987315,
      0.0662639666733853,
      0.0633546382874942,
      0.06071098789957165,
      0.05684491924815543,
      0.06108804277493291,
      0.06221645995627831,
      0.05584874374879817,
      0.05468682215918661,
      0.057981849577231064,
      0.051961338451483985
    ],
    "candidate_indices": [
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24,
      25,
      26,
      27,
      28,
      29,
      30,
      31,
      32,
      33,
      34,
      35,
      36,
      37,
      38,
      39,
      40,
      41,
      42,
      43,
      44,
      45,
      46,
      47,
      48,
      49,
      50,
      51,
      52,
      53,
      54,
      55,
      56,
      57,
      58,
      59,
      60,
      61,
      62,
      63,
      64,
      65,
      66,
      67,
      68,
      69,
      70,
      71,
      72,
      73,
      74,
      75,
      76,
      77,
      78,
      79,
      80,
      81,
      82,
      83,
      84,
      85,
      86,
      87,
      88,
      89,
      90,
      91,
      92,
      93,
      94,
      95,
      96,
      97,
      98,
      99,
      100,
      101,
      102,
      103,
      104,
      105,
      106,
      107,
      108,
      109,
      110,
      111,
      112,
      113,
      114,
      115,
      116,
      117,
      118,
      119,
      120,
      121,
      122,
      123,
      124,
      125,
      126,
      127,
      128,
      129,
      130,
      131,
      132,
      133,
      134,
      135,
      136,
      137,
      138,
      139,
      140,
      141,
      142,
      143,
      144,
      145,
      146,
      147,
      148,
      149,
      150,
      151,
      152,
      153,
      154,
      155,
      156,
      157,
      158,
      159,
      160,
      161,
      162,
      163,
      164,
      165,
      166,
      167,
      168,
      169,
      170,
      171,
      172,
      173,
      174,
      175,
      176,
      177,
      178,
      179,
      180,
      181,
      182,
      183,
      184,
      185,
      186,
      187,
      188,
      189,
      190,
      191,
      192,
      193,
      194,
      195,
      196,
      197,
      198,
      199,
      200,
      201,
      202,
      203,
      204,
      205,
      206,
      207,
      208,
      209,
      210,
      211,
      212,
      213,
      214,
      215,
      216,
      217,
      218,
      219,
      220,
      221,
      222,
      223,
      224,
      225,
      226,
      227,
      228,
      229,
      230,
      231,
      232,
      233,
      234,
      235,
      236,
      237,
      238,
      239,
      240,
      241,
      242,
      243,
      244,
      245,
      246,
      247,
      248,
      249,
      250,
      251,
      252,
      253,
      254,
      255,
      256,
      257,
      258,
      259,
      260,
      261,
      262,
      263,
      264,
      265,
      266,
      267,
      268,
      269,
      270,
      271,
      272,
      273,
      274,
      275,
      276,
      277,
      278,
      279,
      280,
      281,
      282,
      283,
      284,
      285,
      286,
      287,
      288,
      289,
      290,
      291,
      292,
      293,
      294,
      295,
      296,
      297,
      298,
      299,
      300,
      301,
      302,
      303,
      304,
      305,
      306,
      307,
      308,
      309,
      310,
      311,
      312,
      313,
      314,
      315,
      316,
      317,
      318,
      319,
      320,
      321,
      322,
      323,
      324,
      325,
      326,
      327,
      328,
      329,
      330,
      331,
      332,
      333,
      334,
      335,
      336,
      337,
      338,
      339,
      340,
      341,
      342,
      343,
      344,
      345,
      346,
      347,
      348,
      349,
      350,
      351,
      352,
      353,
      354,
      355,
      356,
      357,
      358,
      359,
      360,
      361,
      362,
      363,
      364,
      365,
      366,
      367,
      368,
      369,
      370,
      371,
      372,
      373,
      374,
      375,
      376,
      377,
      378,
      379,
      380,
      381,
      382,
      383,
      384,
      385,
      386,
      387,
      388,
      389,
      390,
      391,
      392,
      393,
      394,
      395,
      396,
      397,
      398,
      399,
      400,
      401,
      402,
      403,
      404,
      405,
      406,
      407,
      408,
      409,
      410,
      411,
      412,
      413,
      414,
      415,
      416,
      417,
      418,
      419,
      420,
      421,
      422,
      423,
      424,
      425,
      426,
      427,
      428,
      429,
      430,
      431,
      432,
      433,
      434,
      435,
      436,
      437,
      438,
      439,
      440,
      441,
      442,
      443,
      444,
      445,
      446,
      447,
      448,
      449,
      450,
      451,
      452,
      453,
      454,
      455,
      456,
      457,
      458,
      459,
      460,
      461,
      462,
      463,
      464,
      465,
      466,
      467,
      468,
      469,
      470,
      471,
      472,
      473,
      474,
      475,
      476,
      477,
      478,
      479,
      480,
      481,
      482,
      483,
      484,
      485,
      486,
      487,
      488,
      489,
      490,
      491,
      492,
      493,
      494,
      495
    ],
    "count": 48,
    "train_only": true,
    "embedded": true
  }
}
```

Calibration: [calibration.json](calibration.json)
Sample provenance: [provenance.json](provenance.json)

MSE is recorded as loss; objective and individual penalty histories are recorded separately.

![Training objectives](objectives.png)

## Training trial alignment

Only training cues receive residual onset correction. Validation and test retain global alignment.

![Trial alignment diagnostics](trial_alignment.png)

Per-trial records: [preprocessing.json](preprocessing.json)

## Output processing

- latching filter: disabled
- deadband: disabled
- kalman filter: disabled

Reported metrics and plots use raw model predictions.
Raw metrics are also saved in [metrics.json](metrics.json); raw means before external postprocessing, including any transforms embedded in the model.

## Test-set metrics (per DOF)

| DOF | RMSE | MAE | R² | Corr |
|---|---|---|---|---|
| thumb | 0.3398 | 0.2088 | 0.603 | 0.779 |
| index | 0.3315 | 0.2025 | 0.642 | 0.806 |
| mrp | 0.3300 | 0.1939 | 0.636 | 0.798 |
| thumb_int | 0.1866 | 0.0766 | 0.487 | 0.712 |
| wrist_fe | 0.1931 | 0.0894 | 0.530 | 0.739 |
| wrist_rot | 0.2046 | 0.0801 | 0.597 | 0.778 |

**Mean per-DOF RMSE: 0.2643   Mean correlation: 0.769**

Overall RMSE across all samples and DOFs: 0.2733. Overall MSE: 0.0747. Overall MAE: 0.1419.

N/A denotes an undefined statistic: R² for constant targets, or correlation when either signal is constant. Mean correlation excludes undefined DOFs. All metrics use every evaluated sample.

## Model

- Registered model: mamba_decoder
- Model file: [model.keras](model.keras)
- Architecture: Dense(units=64, activation=linear) --> MambaBlock --> ReferenceLayerNorm --> ReferenceLayerNorm --> Dense(units=192, activation=relu) --> Dense(units=6, activation=linear)
- Parameters: 49926
- Loss: mse_pinn_jacobian
- Optimizer: adamw; initial learning rate: 0.0005
- Batch size: 64
- Feature/target normalization embedded in model: no
- Epochs completed: 500 of 500 maximum
- Best validation loss: 0.069603 at epoch 292

## Predictions plot sources

The time-series plot spans all 48848 evaluated samples in concatenated test-segment order. Long traces are subsampled for rendering; gaps mark segment boundaries. Ranges below are zero-based, with the end index excluded.

| # | Sample range [start, end) | KDF file | Segment |
|---|---|---|---|
| 1 | [0, 271) | Pinch_KDFs32/trainKDF_20260816-142103.kdf | trial_19_continuous0 |
| 2 | [271, 542) | Pinch_KDFs32/trainKDF_20260816-142103.kdf | trial_18_continuous0 |
| 3 | [542, 752) | individual_KDFs32/trainKDF_20260815-112828.kdf | trial_1193_continuous0 |
| 4 | [752, 999) | combo_flatPalmThumb_KDFs32/trainKDF_20260807-140545.kdf | trial_415_continuous0 |
| 5 | [999, 1240) | individual_KDFs32/trainKDF_20260906-065057.kdf | trial_1266_continuous0 |
| 6 | [1240, 1477) | combo_flatPalmThumb_KDFs32/trainKDF_20260630-190040.kdf | trial_353_continuous0 |
| 7 | [1477, 1687) | individual_KDFs32/trainKDF_20260630-191246.kdf | trial_1072_continuous0 |
| 8 | [1687, 1924) | combo_flatPalmThumb_KDFs32/trainKDF_20260629-204718.kdf | trial_341_continuous0 |
| 9 | [1924, 2161) | hook_KDFs32/trainKDF_20260728-212231.kdf | trial_469_continuous0 |
| 10 | [2161, 2408) | combo_flatPalmThumb_KDFs32/trainKDF_20260722-210559.kdf | trial_375_continuous0 |
| 11 | [2408, 2645) | hook_KDFs32/trainKDF_20260807-140031.kdf | trial_478_continuous0 |
| 12 | [2645, 2928) | Pinch_KDFs32/trainKDF_20260816-142103.kdf | trial_22_continuous0 |
| 13 | [2928, 3175) | combo_flatPalmThumb_KDFs32/trainKDF_20260712-104433.kdf | trial_365_continuous0 |
| 14 | [3175, 3385) | individual_KDFs32/trainKDF_20260629-190716.kdf | trial_1021_continuous0 |
| 15 | [3385, 3596) | individual_KDFs32/trainKDF_20260906-091724.kdf | trial_1311_continuous0 |
| 16 | [3596, 3833) | hook_KDFs32/trainKDF_20260630-061710.kdf | trial_450_continuous0 |
| 17 | [3833, 4074) | individual_KDFs32/trainKDF_20260831-071603.kdf | trial_1242_continuous0 |
| 18 | [4074, 4321) | combo_flatPalmThumb_KDFs32/trainKDF_20260831-073909.kdf | trial_445_continuous0 |
| 19 | [4321, 4559) | combo_flatPalmThumb_KDFs32/trainKDF_20260630-190040.kdf | trial_352_continuous0 |
| 20 | [4559, 4796) | hook_KDFs32/trainKDF_20260630-061710.kdf | trial_452_continuous0 |
| 21 | [4796, 5006) | individual_KDFs32/trainKDF_20260815-112828.kdf | trial_1192_continuous0 |
| 22 | [5006, 5243) | combo_flatPalmThumb_KDFs32/trainKDF_20260722-210559.kdf | trial_374_continuous0 |
| 23 | [5243, 5480) | combo_flatPalmThumb_KDFs32/trainKDF_20260722-210559.kdf | trial_373_continuous0 |
| 24 | [5480, 5690) | individual_KDFs32/trainKDF_20260630-191246.kdf | trial_1073_continuous0 |
| 25 | [5690, 5937) | combo_flatPalmThumb_KDFs32/trainKDF_20260724-163754.kdf | trial_385_continuous0 |
| 26 | [5937, 6166) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_25_continuous0 |
| 27 | [6166, 6370) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_26_continuous0 |
| 28 | [6370, 6574) | combo_FlexExt_KDFs32/trainKDF_20260802-094239.kdf | trial_42_continuous0 |
| 29 | [6574, 6793) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_29_continuous0 |
| 30 | [6793, 6997) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_30_continuous0 |
| 31 | [6997, 7201) | combo_FlexExt_KDFs32/trainKDF_20260802-094239.kdf | trial_46_continuous0 |
| 32 | [7201, 7420) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_33_continuous0 |
| 33 | [7420, 7624) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_34_continuous0 |
| 34 | [7624, 7828) | combo_FlexExt_KDFs32/trainKDF_20260802-094239.kdf | trial_50_continuous0 |
| 35 | [7828, 8046) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_37_continuous0 |
| 36 | [8046, 8250) | combo_FlexExt_KDFs32/trainKDF_20260722-203424.kdf | trial_38_continuous0 |
| 37 | [8250, 8454) | combo_FlexExt_KDFs32/trainKDF_20260802-094239.kdf | trial_54_continuous0 |
| 38 | [8454, 8737) | combo_KeyGrip_KDFs32/trainKDF_20260816-135341.kdf | trial_115_continuous0 |
| 39 | [8737, 9019) | combo_KeyGrip_KDFs32/trainKDF_20260816-135341.kdf | trial_114_continuous0 |
| 40 | [9019, 9301) | combo_KeyGrip_KDFs32/trainKDF_20260816-135341.kdf | trial_119_continuous0 |
| 41 | [9301, 9584) | combo_KeyGrip_KDFs32/trainKDF_20260816-135341.kdf | trial_118_continuous0 |
| 42 | [9584, 9867) | combo_KeyGrip_KDFs32/trainKDF_20260816-135341.kdf | trial_123_continuous0 |
| 43 | [9867, 10149) | combo_KeyGrip_KDFs32/trainKDF_20260816-135341.kdf | trial_122_continuous0 |
| 44 | [10149, 10353) | combo_Pinch_KDFs32/trainKDF_20260731-121432.kdf | trial_145_continuous0 |
| 45 | [10353, 10557) | combo_Pinch_KDFs32/trainKDF_20260731-123346.kdf | trial_162_continuous0 |
| 46 | [10557, 10761) | combo_Pinch_KDFs32/trainKDF_20260731-121432.kdf | trial_146_continuous0 |
| 47 | [10761, 10965) | combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf | trial_194_continuous0 |
| 48 | [10965, 11194) | combo_Pinch_KDFs32/trainKDF_20260731-121045.kdf | trial_125_continuous0 |
| 49 | [11194, 11413) | combo_Pinch_KDFs32/trainKDF_20260731-123346.kdf | trial_164_continuous0 |
| 50 | [11413, 11632) | combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf | trial_196_continuous0 |
| 51 | [11632, 11851) | combo_Pinch_KDFs32/trainKDF_20260731-121045.kdf | trial_129_continuous0 |
| 52 | [11851, 12055) | combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf | trial_198_continuous0 |
| 53 | [12055, 12274) | combo_Pinch_KDFs32/trainKDF_20260731-123346.kdf | trial_168_continuous0 |
| 54 | [12274, 12493) | combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf | trial_200_continuous0 |
| 55 | [12493, 12712) | combo_Pinch_KDFs32/trainKDF_20260731-121045.kdf | trial_133_continuous0 |
| 56 | [12712, 12916) | combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf | trial_202_continuous0 |
| 57 | [12916, 13135) | combo_Pinch_KDFs32/trainKDF_20260731-123346.kdf | trial_172_continuous0 |
| 58 | [13135, 13354) | combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf | trial_204_continuous0 |
| 59 | [13354, 13573) | combo_Pinch_KDFs32/trainKDF_20260731-121045.kdf | trial_137_continuous0 |
| 60 | [13573, 13777) | combo_Pinch_KDFs32/trainKDF_20260816-131633.kdf | trial_206_continuous0 |
| 61 | [13777, 13981) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_257_continuous0 |
| 62 | [13981, 14185) | combo_Rotation_KDFs32/trainKDF_20260816-133424.kdf | trial_321_continuous0 |
| 63 | [14185, 14413) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_256_continuous0 |
| 64 | [14413, 14617) | combo_Rotation_KDFs32/trainKDF_20260804-222140.kdf | trial_305_continuous0 |
| 65 | [14617, 14845) | combo_Rotation_KDFs32/trainKDF_20260515-134603.kdf | trial_224_continuous0 |
| 66 | [14845, 15049) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_261_continuous0 |
| 67 | [15049, 15253) | combo_Rotation_KDFs32/trainKDF_20260816-133424.kdf | trial_325_continuous0 |
| 68 | [15253, 15472) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_260_continuous0 |
| 69 | [15472, 15676) | combo_Rotation_KDFs32/trainKDF_20260804-222140.kdf | trial_309_continuous0 |
| 70 | [15676, 15895) | combo_Rotation_KDFs32/trainKDF_20260515-134603.kdf | trial_228_continuous0 |
| 71 | [15895, 16099) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_265_continuous0 |
| 72 | [16099, 16303) | combo_Rotation_KDFs32/trainKDF_20260816-133424.kdf | trial_329_continuous0 |
| 73 | [16303, 16522) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_264_continuous0 |
| 74 | [16522, 16726) | combo_Rotation_KDFs32/trainKDF_20260804-222140.kdf | trial_313_continuous0 |
| 75 | [16726, 16945) | combo_Rotation_KDFs32/trainKDF_20260515-134603.kdf | trial_232_continuous0 |
| 76 | [16945, 17149) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_269_continuous0 |
| 77 | [17149, 17353) | combo_Rotation_KDFs32/trainKDF_20260816-133424.kdf | trial_333_continuous0 |
| 78 | [17353, 17572) | combo_Rotation_KDFs32/trainKDF_20260629-194237.kdf | trial_268_continuous0 |
| 79 | [17572, 17776) | combo_Rotation_KDFs32/trainKDF_20260804-222140.kdf | trial_317_continuous0 |
| 80 | [17776, 17995) | combo_Rotation_KDFs32/trainKDF_20260515-134603.kdf | trial_236_continuous0 |
| 81 | [17995, 18232) | combo_flatPalmThumb_KDFs32/trainKDF_20260731-125046.kdf | trial_397_continuous0 |
| 82 | [18232, 18469) | combo_flatPalmThumb_KDFs32/trainKDF_20260630-190040.kdf | trial_346_continuous0 |
| 83 | [18469, 18706) | combo_flatPalmThumb_KDFs32/trainKDF_20260731-125046.kdf | trial_398_continuous0 |
| 84 | [18706, 18943) | combo_flatPalmThumb_KDFs32/trainKDF_20260712-104433.kdf | trial_359_continuous0 |
| 85 | [18943, 19210) | combo_flatPalmThumb_KDFs32/trainKDF_20260722-210559.kdf | trial_370_continuous0 |
| 86 | [19210, 19477) | combo_flatPalmThumb_KDFs32/trainKDF_20260816-143446.kdf | trial_430_continuous0 |
| 87 | [19477, 19714) | combo_flatPalmThumb_KDFs32/trainKDF_20260815-104043.kdf | trial_417_continuous0 |
| 88 | [19714, 19951) | combo_flatPalmThumb_KDFs32/trainKDF_20260728-210948.kdf | trial_387_continuous0 |
| 89 | [19951, 20188) | combo_flatPalmThumb_KDFs32/trainKDF_20260815-104043.kdf | trial_419_continuous0 |
| 90 | [20188, 20425) | hook_KDFs32/trainKDF_20260630-061710.kdf | trial_446_continuous0 |
| 91 | [20425, 20693) | hook_KDFs32/trainKDF_20260728-212231.kdf | trial_467_continuous0 |
| 92 | [20693, 20853) | hook_KDFs32/trainKDF_20260728-212215.kdf | trial_462_continuous0 |
| 93 | [20853, 21090) | hook_KDFs32/trainKDF_20260630-061710.kdf | trial_447_continuous0 |
| 94 | [21090, 21329) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_488_continuous0 |
| 95 | [21329, 21565) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_521_continuous0 |
| 96 | [21565, 21804) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_776_continuous0 |
| 97 | [21804, 22040) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_841_continuous0 |
| 98 | [22040, 22276) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_585_continuous0 |
| 99 | [22276, 22513) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_906_continuous0 |
| 100 | [22513, 22749) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_745_continuous0 |
| 101 | [22749, 22988) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_872_continuous0 |
| 102 | [22988, 23227) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_584_continuous0 |
| 103 | [23227, 23466) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_492_continuous0 |
| 104 | [23466, 23703) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_525_continuous0 |
| 105 | [23703, 23942) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_780_continuous0 |
| 106 | [23942, 24179) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_845_continuous0 |
| 107 | [24179, 24416) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_589_continuous0 |
| 108 | [24416, 24653) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_910_continuous0 |
| 109 | [24653, 24890) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_749_continuous0 |
| 110 | [24890, 25129) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_876_continuous0 |
| 111 | [25129, 25368) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_588_continuous0 |
| 112 | [25368, 25602) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_496_continuous0 |
| 113 | [25602, 25839) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_529_continuous0 |
| 114 | [25839, 26073) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_784_continuous0 |
| 115 | [26073, 26310) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_849_continuous0 |
| 116 | [26310, 26547) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_593_continuous0 |
| 117 | [26547, 26784) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_914_continuous0 |
| 118 | [26784, 27021) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_753_continuous0 |
| 119 | [27021, 27255) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_880_continuous0 |
| 120 | [27255, 27489) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_592_continuous0 |
| 121 | [27489, 27727) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_500_continuous0 |
| 122 | [27727, 27964) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_533_continuous0 |
| 123 | [27964, 28202) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_788_continuous0 |
| 124 | [28202, 28439) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_853_continuous0 |
| 125 | [28439, 28676) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_597_continuous0 |
| 126 | [28676, 28913) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_918_continuous0 |
| 127 | [28913, 29150) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_757_continuous0 |
| 128 | [29150, 29388) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_884_continuous0 |
| 129 | [29388, 29626) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_596_continuous0 |
| 130 | [29626, 29865) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_504_continuous0 |
| 131 | [29865, 30102) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_537_continuous0 |
| 132 | [30102, 30341) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_792_continuous0 |
| 133 | [30341, 30578) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_857_continuous0 |
| 134 | [30578, 30815) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_601_continuous0 |
| 135 | [30815, 31052) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_922_continuous0 |
| 136 | [31052, 31289) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_761_continuous0 |
| 137 | [31289, 31528) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_888_continuous0 |
| 138 | [31528, 31767) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_600_continuous0 |
| 139 | [31767, 32006) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_508_continuous0 |
| 140 | [32006, 32243) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_541_continuous0 |
| 141 | [32243, 32482) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_796_continuous0 |
| 142 | [32482, 32719) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_861_continuous0 |
| 143 | [32719, 32956) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_605_continuous0 |
| 144 | [32956, 33193) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_926_continuous0 |
| 145 | [33193, 33430) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_765_continuous0 |
| 146 | [33430, 33669) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_892_continuous0 |
| 147 | [33669, 33908) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_604_continuous0 |
| 148 | [33908, 34146) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_512_continuous0 |
| 149 | [34146, 34383) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_545_continuous0 |
| 150 | [34383, 34621) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_800_continuous0 |
| 151 | [34621, 34858) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_865_continuous0 |
| 152 | [34858, 35095) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_609_continuous0 |
| 153 | [35095, 35332) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_930_continuous0 |
| 154 | [35332, 35569) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_769_continuous0 |
| 155 | [35569, 35807) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_896_continuous0 |
| 156 | [35807, 36045) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_608_continuous0 |
| 157 | [36045, 36284) | individual_DigitGrips_KDFs32/trainKDF_20260517-083919.kdf | trial_516_continuous0 |
| 158 | [36284, 36521) | individual_DigitGrips_KDFs32/trainKDF_20260630-184746.kdf | trial_549_continuous0 |
| 159 | [36521, 36760) | individual_DigitGrips_KDFs32/trainKDF_20260815-104611.kdf | trial_804_continuous0 |
| 160 | [36760, 36997) | individual_DigitGrips_KDFs32/trainKDF_20260816-141103.kdf | trial_869_continuous0 |
| 161 | [36997, 37234) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_613_continuous0 |
| 162 | [37234, 37471) | individual_DigitGrips_KDFs32/trainKDF_20260906-070654.kdf | trial_934_continuous0 |
| 163 | [37471, 37708) | individual_DigitGrips_KDFs32/trainKDF_20260813-054137.kdf | trial_773_continuous0 |
| 164 | [37708, 37947) | individual_DigitGrips_KDFs32/trainKDF_20260831-072454.kdf | trial_900_continuous0 |
| 165 | [37947, 38186) | individual_DigitGrips_KDFs32/trainKDF_20260731-130535.kdf | trial_612_continuous0 |
| 166 | [38186, 38396) | individual_KDFs32/trainKDF_20260906-091724.kdf | trial_1309_continuous0 |
| 167 | [38396, 38606) | individual_KDFs32/trainKDF_20260906-085831.kdf | trial_1285_continuous0 |
| 168 | [38606, 39041) | individual_KDFs32/individualKDFs_trainKDF_20260920-132526.kdf | trial_968_continuous0 |
| 169 | [39041, 39243) | individual_KDFs32/trainKDF_20260816-130817.kdf | trial_1211_continuous0 |
| 170 | [39243, 39453) | individual_KDFs32/trainKDF_20260515-131331.kdf | trial_993_continuous0 |
| 171 | [39453, 39663) | individual_KDFs32/trainKDF_20260804-215902.kdf | trial_1164_continuous0 |
| 172 | [39663, 39873) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1044_continuous0 |
| 173 | [39873, 40075) | individual_KDFs32/trainKDF_20260629-192652.kdf | trial_1040_continuous0 |
| 174 | [40075, 40285) | individual_KDFs32/trainKDF_20260728-205908.kdf | trial_1093_continuous0 |
| 175 | [40285, 40495) | individual_KDFs32/trainKDF_20260906-091724.kdf | trial_1308_continuous0 |
| 176 | [40495, 40926) | individual_KDFs32/individualKDFs_trainKDF_20260920-132526.kdf | trial_976_continuous0 |
| 177 | [40926, 41132) | individual_KDFs32/trainKDF_20260515-131331.kdf | trial_1001_continuous0 |
| 178 | [41132, 41341) | individual_KDFs32/trainKDF_20260815-112828.kdf | trial_1195_continuous0 |
| 179 | [41341, 41547) | individual_KDFs32/trainKDF_20260831-071603.kdf | trial_1244_continuous0 |
| 180 | [41547, 41753) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1052_continuous0 |
| 181 | [41753, 41960) | individual_KDFs32/trainKDF_20260906-085831.kdf | trial_1293_continuous0 |
| 182 | [41960, 42166) | individual_KDFs32/trainKDF_20260804-215902.kdf | trial_1172_continuous0 |
| 183 | [42166, 42375) | individual_KDFs32/trainKDF_20260906-065057.kdf | trial_1267_continuous0 |
| 184 | [42375, 42584) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1051_continuous0 |
| 185 | [42584, 43013) | individual_KDFs32/individualKDFs_trainKDF_20260920-132526.kdf | trial_980_continuous0 |
| 186 | [43013, 43220) | individual_KDFs32/trainKDF_20260515-131331.kdf | trial_1005_continuous0 |
| 187 | [43220, 43428) | individual_KDFs32/trainKDF_20260815-112828.kdf | trial_1199_continuous0 |
| 188 | [43428, 43635) | individual_KDFs32/trainKDF_20260831-071603.kdf | trial_1248_continuous0 |
| 189 | [43635, 43842) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1056_continuous0 |
| 190 | [43842, 44047) | individual_KDFs32/trainKDF_20260906-085831.kdf | trial_1297_continuous0 |
| 191 | [44047, 44254) | individual_KDFs32/trainKDF_20260804-215902.kdf | trial_1176_continuous0 |
| 192 | [44254, 44462) | individual_KDFs32/trainKDF_20260906-065057.kdf | trial_1271_continuous0 |
| 193 | [44462, 44670) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1055_continuous0 |
| 194 | [44670, 45101) | individual_KDFs32/individualKDFs_trainKDF_20260920-132526.kdf | trial_984_continuous0 |
| 195 | [45101, 45308) | individual_KDFs32/trainKDF_20260515-131331.kdf | trial_1009_continuous0 |
| 196 | [45308, 45516) | individual_KDFs32/trainKDF_20260815-112828.kdf | trial_1203_continuous0 |
| 197 | [45516, 45723) | individual_KDFs32/trainKDF_20260831-071603.kdf | trial_1252_continuous0 |
| 198 | [45723, 45930) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1060_continuous0 |
| 199 | [45930, 46137) | individual_KDFs32/trainKDF_20260906-085831.kdf | trial_1301_continuous0 |
| 200 | [46137, 46344) | individual_KDFs32/trainKDF_20260804-215902.kdf | trial_1180_continuous0 |
| 201 | [46344, 46552) | individual_KDFs32/trainKDF_20260906-065057.kdf | trial_1275_continuous0 |
| 202 | [46552, 46760) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1059_continuous0 |
| 203 | [46760, 47190) | individual_KDFs32/individualKDFs_trainKDF_20260920-132526.kdf | trial_988_continuous0 |
| 204 | [47190, 47397) | individual_KDFs32/trainKDF_20260515-131331.kdf | trial_1013_continuous0 |
| 205 | [47397, 47605) | individual_KDFs32/trainKDF_20260815-112828.kdf | trial_1207_continuous0 |
| 206 | [47605, 47812) | individual_KDFs32/trainKDF_20260831-071603.kdf | trial_1256_continuous0 |
| 207 | [47812, 48019) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1064_continuous0 |
| 208 | [48019, 48225) | individual_KDFs32/trainKDF_20260906-085831.kdf | trial_1305_continuous0 |
| 209 | [48225, 48432) | individual_KDFs32/trainKDF_20260804-215902.kdf | trial_1184_continuous0 |
| 210 | [48432, 48640) | individual_KDFs32/trainKDF_20260906-065057.kdf | trial_1279_continuous0 |
| 211 | [48640, 48848) | individual_KDFs32/trainKDF_20260629-192714.kdf | trial_1063_continuous0 |

## Plots

### Training history

![Training history](loss.png)

### Predictions vs. ground truth (time series)

![Predictions vs. ground truth (time series)](predictions.png)

### Predictions vs. ground truth (scatter)

![Predictions vs. ground truth (scatter)](predictions_scatter.png)

Scatter plots show up to 10,000 evenly sampled points per DOF; the dashed line is perfect agreement.

## Spotlight file

Source: Pinch_KDFs32/trainKDF_20260816-142103.kdf

This spot-check uses only the 825 held-out samples from this recording, with the same output processing as the overall report. The source is selected deterministically as the first test-recording path in sorted order; this is not a whole-file or independent evaluation.

| DOF | RMSE | MAE | R² | Corr |
|---|---|---|---|---|
| thumb | 0.3425 | 0.2598 | 0.746 | 0.919 |
| index | 0.2942 | 0.2296 | 0.813 | 0.939 |
| mrp | 0.5160 | 0.3620 | -0.484 | 0.537 |
| thumb_int | 0.0244 | 0.0162 | N/A | N/A |
| wrist_fe | 0.1596 | 0.0899 | N/A | N/A |
| wrist_rot | 0.0211 | 0.0128 | N/A | N/A |

![Spotlight predictions](spotlight_predictions.png)

## Run records

- [config.json](config.json)
- [run.json](run.json)
- [selection.json](selection.json)
- [splits.json](splits.json)
- [metrics.json](metrics.json)
- [history.json](history.json)
- [spotlight_metrics.json](spotlight_metrics.json)
