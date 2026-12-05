/// Data classes for the JSON returned by the FastAPI server.
library;

double? _d(dynamic v) => v == null ? null : (v as num).toDouble();
int? _i(dynamic v) => v == null ? null : (v as num).toInt();
DateTime? _t(dynamic v) => v == null ? null : DateTime.parse(v as String).toLocal();

class TestStats {
  final double? accuracy;
  final double? ci95;
  final double? pValue;
  final double? confidentAccuracy;
  final double? confidentCi95;
  final double? coverage;
  final int? nTest;
  final double? independentPeriods;
  final double? priorAccuracy;
  final bool beatsPrior;
  final double? gatedAccuracy;
  final double? gatedCi95;
  final double? gatedCoverage;
  final Map<String, RegimeStats> byRegime;

  const TestStats({
    this.accuracy,
    this.ci95,
    this.pValue,
    this.confidentAccuracy,
    this.confidentCi95,
    this.coverage,
    this.nTest,
    this.independentPeriods,
    this.priorAccuracy,
    this.beatsPrior = false,
    this.gatedAccuracy,
    this.gatedCi95,
    this.gatedCoverage,
    this.byRegime = const {},
  });

  factory TestStats.fromJson(Map<String, dynamic> j) => TestStats(
        accuracy: _d(j['accuracy']),
        ci95: _d(j['ci95']),
        pValue: _d(j['p_value']),
        confidentAccuracy: _d(j['confident_accuracy']),
        confidentCi95: _d(j['confident_ci95']),
        coverage: _d(j['coverage']),
        nTest: _i(j['n_test']),
        independentPeriods: _d(j['independent_periods']),
        priorAccuracy: _d(j['prior_accuracy']),
        beatsPrior: j['beats_prior'] == true,
        gatedAccuracy: _d(j['gated_accuracy']),
        gatedCi95: _d(j['gated_ci95']),
        gatedCoverage: _d(j['gated_coverage']),
        byRegime: {
          for (final e in ((j['by_regime'] as Map?) ?? {}).entries)
            e.key as String: RegimeStats.fromJson(e.value as Map<String, dynamic>),
        },
      );
}

/// Test accuracy of a model in one market regime.
class RegimeStats {
  final double? share;
  final double? accuracy;
  final double? confidentAccuracy;
  final int confidentN;

  const RegimeStats({this.share, this.accuracy, this.confidentAccuracy, this.confidentN = 0});

  factory RegimeStats.fromJson(Map<String, dynamic> j) => RegimeStats(
        share: _d(j['share']),
        accuracy: _d(j['accuracy']),
        confidentAccuracy: _d(j['confident_accuracy']),
        confidentN: _i(j['confident_n']) ?? 0,
      );
}

class ForecastItem {
  final String horizon; // 1h, 4h, 1d, 1w
  final int hours;
  final String label; // "1 hour", ...
  final DateTime targetTime;
  final String status; // ok | not_trained | error
  final double? pUp;
  final String? direction; // UP | DOWN
  final String? strength; // coin flip | slight | clear
  final bool confident;
  final double? threshold;
  final String? model;
  final String? modelSource;
  final DateTime? trainedUntil;
  final TestStats? test;
  final String? error;
  final String? regime;
  final bool noSignal;
  final List<String> blockedRegimes;
  final String? featureSet;

  const ForecastItem({
    required this.horizon,
    required this.hours,
    required this.label,
    required this.targetTime,
    required this.status,
    this.pUp,
    this.direction,
    this.strength,
    this.confident = false,
    this.threshold,
    this.model,
    this.modelSource,
    this.trainedUntil,
    this.test,
    this.error,
    this.regime,
    this.noSignal = false,
    this.blockedRegimes = const [],
    this.featureSet,
  });

  bool get isOk => status == 'ok' && pUp != null;
  bool get isUp => (pUp ?? 0.5) >= 0.5;
  double get pDown => 1 - (pUp ?? 0.5);

  /// Probability of the predicted direction (always >= 50%).
  double get confidence => isUp ? (pUp ?? 0.5) : pDown;

  factory ForecastItem.fromJson(Map<String, dynamic> j) => ForecastItem(
        horizon: j['horizon'] as String,
        hours: _i(j['hours']) ?? 1,
        label: j['label'] as String? ?? j['horizon'] as String,
        targetTime: _t(j['target_time']) ?? DateTime.now(),
        status: j['status'] as String? ?? 'ok',
        pUp: _d(j['p_up']),
        direction: j['direction'] as String?,
        strength: j['strength'] as String?,
        confident: j['confident'] == true,
        threshold: _d(j['threshold']),
        model: j['model'] as String?,
        modelSource: j['model_source'] as String?,
        trainedUntil: _t(j['trained_until']),
        test: j['test'] == null ? null : TestStats.fromJson(j['test'] as Map<String, dynamic>),
        error: j['error'] as String?,
        regime: j['regime'] as String?,
        noSignal: j['no_signal'] == true,
        blockedRegimes: (j['blocked_regimes'] as List? ?? []).map((e) => e.toString()).toList(),
        featureSet: j['feature_set'] as String?,
      );
}

/// Current market regime: trend up, trend down, range or mixed.
class MarketRegime {
  final String label;
  final double? efficiency;
  final double? adx;

  const MarketRegime(this.label, {this.efficiency, this.adx});

  factory MarketRegime.fromJson(Map<String, dynamic> j) =>
      MarketRegime(j['label'] as String, efficiency: _d(j['efficiency']), adx: _d(j['adx']));
}

/// One row of the top-down view: the trend on 1h, 4h, 1d or 1w candles.
class TimeframeRow {
  final String timeframe;
  final bool up;
  final double change;
  final double rsi;

  const TimeframeRow(this.timeframe, this.up, this.change, this.rsi);

  factory TimeframeRow.fromJson(Map<String, dynamic> j) => TimeframeRow(
        j['timeframe'] as String,
        j['trend'] == 'up',
        _d(j['change']) ?? 0,
        _d(j['rsi']) ?? 50,
      );
}

class Indicator {
  final String name;
  final String value;
  final String reading;

  const Indicator(this.name, this.value, this.reading);

  factory Indicator.fromJson(Map<String, dynamic> j) =>
      Indicator(j['name'] as String, j['value'] as String, j['reading'] as String);
}

class ForecastResponse {
  final String symbol;
  final DateTime baseCloseTime;
  final double baseClose;
  final double? priceNow;
  final double minutesSinceClose;
  final bool dataIsStale;
  final DateTime generatedAt;
  final List<ForecastItem> forecasts;
  final List<Indicator> indicators;
  final MarketRegime? regime;
  final List<TimeframeRow> timeframes;
  final int? agreementUp;
  final int agreementTotal;
  final double? distMa50d;
  final double? distMa200d;
  final double? rangePos30d;

  const ForecastResponse({
    required this.symbol,
    required this.baseCloseTime,
    required this.baseClose,
    required this.priceNow,
    required this.minutesSinceClose,
    required this.dataIsStale,
    required this.generatedAt,
    required this.forecasts,
    required this.indicators,
    this.regime,
    this.timeframes = const [],
    this.agreementUp,
    this.agreementTotal = 6,
    this.distMa50d,
    this.distMa200d,
    this.rangePos30d,
  });

  factory ForecastResponse.fromJson(Map<String, dynamic> j) => ForecastResponse(
        symbol: j['symbol'] as String? ?? 'BTCUSDT',
        baseCloseTime: _t(j['base_close_time']) ?? DateTime.now(),
        baseClose: _d(j['base_close']) ?? 0,
        priceNow: _d(j['price_now']),
        minutesSinceClose: _d(j['minutes_since_close']) ?? 0,
        dataIsStale: j['data_is_stale'] == true,
        generatedAt: _t(j['generated_at']) ?? DateTime.now(),
        forecasts: (j['forecasts'] as List? ?? [])
            .map((e) => ForecastItem.fromJson(e as Map<String, dynamic>))
            .toList(),
        indicators: (j['indicators'] as List? ?? [])
            .map((e) => Indicator.fromJson(e as Map<String, dynamic>))
            .toList(),
        regime: j['regime'] == null ? null : MarketRegime.fromJson(j['regime'] as Map<String, dynamic>),
        timeframes: (j['timeframes'] as List? ?? [])
            .map((e) => TimeframeRow.fromJson(e as Map<String, dynamic>))
            .toList(),
        agreementUp: _i((j['agreement'] as Map?)?['up']),
        agreementTotal: _i((j['agreement'] as Map?)?['total']) ?? 6,
        distMa50d: _d((j['levels'] as Map?)?['dist_ma_50d']),
        distMa200d: _d((j['levels'] as Map?)?['dist_ma_200d']),
        rangePos30d: _d((j['levels'] as Map?)?['range_pos_30d']),
      );

  ForecastItem? byHorizon(String code) {
    for (final f in forecasts) {
      if (f.horizon == code) return f;
    }
    return null;
  }
}

class PricePoint {
  final DateTime time;
  final double close;

  const PricePoint(this.time, this.close);

  factory PricePoint.fromJson(Map<String, dynamic> j) =>
      PricePoint(_t(j['time']) ?? DateTime.now(), _d(j['close']) ?? 0);
}

class HistoryItem {
  final String horizon;
  final DateTime baseCloseTime;
  final DateTime targetTime;
  final double baseClose;
  final double pUp;
  final bool confident;
  final double? outcomeClose;
  final bool? correct;

  const HistoryItem({
    required this.horizon,
    required this.baseCloseTime,
    required this.targetTime,
    required this.baseClose,
    required this.pUp,
    required this.confident,
    this.outcomeClose,
    this.correct,
  });

  bool get predictedUp => pUp >= 0.5;

  factory HistoryItem.fromJson(Map<String, dynamic> j) => HistoryItem(
        horizon: j['horizon'] as String,
        baseCloseTime: _t(j['base_close_time']) ?? DateTime.now(),
        targetTime: _t(j['target_time']) ?? DateTime.now(),
        baseClose: _d(j['base_close']) ?? 0,
        pUp: _d(j['p_up']) ?? 0.5,
        confident: j['confident'] == true,
        outcomeClose: _d(j['outcome_close']),
        correct: j['correct'] as bool?,
      );
}

class TrackRecordItem {
  final String horizon;
  final String label;
  final int scored;
  final double? accuracy;
  final int confidentScored;
  final double? confidentAccuracy;

  const TrackRecordItem({
    required this.horizon,
    required this.label,
    required this.scored,
    this.accuracy,
    this.confidentScored = 0,
    this.confidentAccuracy,
  });

  factory TrackRecordItem.fromJson(Map<String, dynamic> j) => TrackRecordItem(
        horizon: j['horizon'] as String,
        label: j['label'] as String? ?? j['horizon'] as String,
        scored: _i(j['scored']) ?? 0,
        accuracy: _d(j['accuracy']),
        confidentScored: _i(j['confident_scored']) ?? 0,
        confidentAccuracy: _d(j['confident_accuracy']),
      );
}
