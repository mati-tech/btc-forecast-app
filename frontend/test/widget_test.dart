import 'package:btc_forecast/api.dart';
import 'package:btc_forecast/main.dart';
import 'package:btc_forecast/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

Map<String, dynamic> _forecastJson(String code, int hours, String label, double pUp, {bool noSignal = false}) => {
      'horizon': code,
      'hours': hours,
      'label': label,
      'target_time': '2026-11-28T${(10 + hours % 10).toString().padLeft(2, '0')}:00:00+00:00',
      'status': 'ok',
      'p_up': pUp,
      'p_down': 1 - pUp,
      'direction': pUp >= 0.5 ? 'UP' : 'DOWN',
      'strength': 'slight',
      'confident': pUp > 0.55,
      'threshold': 0.04,
      'model': 'ensemble',
      'model_source': 'server',
      'trained_until': '2026-11-27T00:00:00+00:00',
      'regime': 'range',
      'no_signal': noSignal,
      'blocked_regimes': noSignal ? ['range'] : <String>[],
      'feature_set': 'v4',
      'test': {
        'accuracy': 0.541,
        'ci95': 0.011,
        'p_value': 0.001,
        'confident_accuracy': 0.58,
        'confident_ci95': 0.03,
        'coverage': 0.15,
        'n_test': 8640,
        'independent_periods': 8640 / hours,
        'prior_accuracy': 0.51,
        'beats_prior': true,
        'gated_accuracy': 0.6,
        'gated_ci95': 0.04,
        'gated_coverage': 0.12,
        'by_regime': {
          'trend up': {'share': 0.3, 'accuracy': 0.56, 'confident_accuracy': 0.61, 'confident_n': 120},
          'trend down': {'share': 0.2, 'accuracy': 0.55, 'confident_accuracy': 0.6, 'confident_n': 80},
          'range': {'share': 0.3, 'accuracy': 0.5, 'confident_accuracy': 0.47, 'confident_n': 90},
          'mixed': {'share': 0.2, 'accuracy': 0.52, 'confident_accuracy': null, 'confident_n': 0},
        },
      },
    };

class FakeApi implements ApiClient {
  final bool training;
  final List<String> historyCalls = [];

  FakeApi({this.training = false});

  @override
  Future<ForecastResponse> forecasts() async {
    if (training) {
      throw const ApiException(503, 'training', 'Training 1 hour model', ['10:00:00 Downloading market data']);
    }
    return ForecastResponse.fromJson({
      'symbol': 'BTCUSDT',
      'base_close_time': '2026-11-28T09:00:00+00:00',
      'base_close': 91234.5,
      'price_now': 91300.0,
      'minutes_since_close': 3.0,
      'data_is_stale': false,
      'generated_at': '2026-11-28T09:03:00+00:00',
      'forecasts': [
        _forecastJson('1h', 1, '1 hour', 0.53),
        _forecastJson('4h', 4, '4 hours', 0.47, noSignal: true),
        _forecastJson('1d', 24, '1 day', 0.56),
        {'horizon': '1w', 'hours': 168, 'label': '1 week', 'target_time': '2026-12-05T09:00:00+00:00',
         'status': 'not_trained'},
      ],
      'regime': {'label': 'range', 'efficiency': 0.04, 'adx': 18.0},
      'timeframes': [
        {'timeframe': '1 hour', 'trend': 'up', 'change': 0.001, 'rsi': 55.0},
        {'timeframe': '4 hours', 'trend': 'down', 'change': -0.004, 'rsi': 45.0},
        {'timeframe': '1 day', 'trend': 'up', 'change': 0.012, 'rsi': 72.0},
        {'timeframe': '1 week', 'trend': 'down', 'change': -0.03, 'rsi': 28.0},
      ],
      'agreement': {'score': -0.33, 'up': 2, 'total': 6},
      'levels': {'dist_ma_50d': 0.021, 'dist_ma_200d': -0.05, 'range_pos_30d': 0.4},
      'indicators': [
        {'name': 'RSI (14h)', 'value': '57', 'reading': 'neutral'},
        {'name': 'Funding rate', 'value': '+0.99 bp / 8h', 'reading': 'normal'},
      ],
    });
  }

  @override
  Future<List<PricePoint>> prices({int hours = 168}) async => [
        for (var i = 0; i < 168; i++)
          PricePoint(DateTime(2026, 11, 21).add(Duration(hours: i)), 90000 + 1000 * (i % 24) / 24),
      ];

  @override
  Future<List<HistoryItem>> history({String? horizon, int limit = 30}) async {
    historyCalls.add(horizon ?? 'all');
    return [
      HistoryItem.fromJson({
        'horizon': horizon ?? '1h',
        'base_close_time': '2026-11-28T08:00:00+00:00',
        'target_time': '2026-11-28T09:00:00+00:00',
        'base_close': 91000.0,
        'p_up': 0.56,
        'confident': true,
        'outcome_close': 91234.5,
        'correct': true,
      }),
    ];
  }

  @override
  Future<List<TrackRecordItem>> trackRecord() async => [
        const TrackRecordItem(horizon: '1h', label: '1 hour', scored: 12, accuracy: 0.58),
        const TrackRecordItem(horizon: '1d', label: '1 day', scored: 0),
      ];
}

void main() {
  testWidgets('dashboard shows the four horizons and opens a detail view', (tester) async {
    tester.view.physicalSize = const Size(1280, 2400);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);

    final api = FakeApi();
    await tester.pumpWidget(BtcForecastApp(api: api, refreshEvery: const Duration(hours: 1)));
    await tester.pumpAndSettle();

    expect(find.text('BTC Forecast'), findsOneWidget);
    expect(find.text('\$91,300.00'), findsOneWidget);
    expect(find.text('2 of 3 horizons lean UP, 1 lean DOWN'), findsOneWidget);
    expect(find.text('1 hour'), findsWidgets);
    expect(find.text('Model not trained yet'), findsOneWidget);
    expect(find.text('53.0%'), findsNWidgets(2));   // 1 hour UP 53%, 4 hours DOWN 53%
    expect(find.text('UP 53.0%'), findsOneWidget);
    expect(find.text('56.0%'), findsOneWidget);     // 1 day UP 56%
    expect(find.text('RSI (14h)'), findsOneWidget);
    expect(find.text('Market: range'), findsOneWidget);
    expect(find.text('Timeframes, top-down'), findsOneWidget);
    expect(find.text('2 of 6 signals point up'), findsOneWidget);
    expect(find.text('RSI 72 high'), findsOneWidget);
    expect(find.text('No signal: range'), findsOneWidget);        // 4 hours: model unreliable in a range
    expect(find.text('Live track record'), findsOneWidget);

    await tester.tap(find.text('1D'));
    await tester.pumpAndSettle();
    expect(find.text('How reliable is the 1 day forecast?'), findsOneWidget);
    expect(find.text('Yes (p < 0.05)'), findsOneWidget);
    expect(find.text('Accuracy by market regime'), findsOneWidget);
    expect(find.textContaining('← now'), findsOneWidget);
    expect(find.text('v4: with regimes and timeframes'), findsOneWidget);
    expect(find.byIcon(Icons.check_circle), findsOneWidget);
    expect(api.historyCalls, ['1d']);

    await tester.pumpWidget(const SizedBox());
  });

  testWidgets('phone width uses one column without overflow', (tester) async {
    tester.view.physicalSize = const Size(390, 3000);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);

    await tester.pumpWidget(BtcForecastApp(api: FakeApi(), refreshEvery: const Duration(hours: 1)));
    await tester.pumpAndSettle();
    expect(find.text('4 hours'), findsWidgets);
    expect(tester.takeException(), isNull);
    await tester.pumpWidget(const SizedBox());
  });

  testWidgets('shows the training screen while the server trains', (tester) async {
    await tester.pumpWidget(BtcForecastApp(api: FakeApi(training: true), refreshEvery: const Duration(hours: 1)));
    await tester.pump();
    await tester.pump();
    expect(find.text('The server is preparing its models'), findsOneWidget);
    expect(find.text('Training 1 hour model'), findsOneWidget);
    await tester.pumpWidget(const SizedBox());
  });
}
