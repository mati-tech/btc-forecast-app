import 'dart:async';

import 'package:flutter/material.dart';

import 'api.dart';
import 'format.dart';
import 'models.dart';
import 'widgets/forecast_card.dart';
import 'widgets/price_chart.dart';
import 'widgets/sections.dart';

const horizonCodes = ['1h', '4h', '1d', '1w'];
const horizonButtons = {'all': 'All', '1h': '1H', '4h': '4H', '1d': '1D', '1w': '1W'};

class DashboardPage extends StatefulWidget {
  final ApiClient api;

  /// How often the page reloads by itself (forecasts change every hour).
  final Duration refreshEvery;

  const DashboardPage({super.key, required this.api, this.refreshEvery = const Duration(seconds: 60)});

  @override
  State<DashboardPage> createState() => _DashboardPageState();
}

class _DashboardPageState extends State<DashboardPage> {
  ForecastResponse? _data;
  List<PricePoint> _prices = const [];
  List<TrackRecordItem> _record = const [];
  final Map<String, List<HistoryItem>> _history = {};
  ApiException? _error;
  bool _loading = true;
  String _selected = 'all';
  Timer? _timer;
  Timer? _retry;

  @override
  void initState() {
    super.initState();
    _load();
    _timer = Timer.periodic(widget.refreshEvery, (_) => _load(quiet: true));
  }

  @override
  void dispose() {
    _timer?.cancel();
    _retry?.cancel();
    super.dispose();
  }

  Future<void> _load({bool quiet = false}) async {
    if (!quiet) setState(() => _loading = true);
    try {
      final data = await widget.api.forecasts();
      final results = await Future.wait([
        widget.api.prices(hours: 168).catchError((_) => <PricePoint>[]),
        widget.api.trackRecord().catchError((_) => <TrackRecordItem>[]),
      ]);
      if (!mounted) return;
      setState(() {
        _data = data;
        _prices = results[0] as List<PricePoint>;
        _record = results[1] as List<TrackRecordItem>;
        _error = null;
        _loading = false;
        _history.clear();
      });
      if (_selected != 'all') _loadHistory(_selected);
    } on ApiException catch (e) {
      if (!mounted) return;
      setState(() {
        _error = e;
        _loading = false;
      });
      // While the server trains its first models, check again every 15 seconds.
      if (e.isTraining && _data == null) {
        _retry?.cancel();
        _retry = Timer(const Duration(seconds: 15), () => _load(quiet: true));
      }
    }
  }

  Future<void> _loadHistory(String code) async {
    try {
      final h = await widget.api.history(horizon: code, limit: 24);
      if (mounted) setState(() => _history[code] = h);
    } on ApiException {
      if (mounted) setState(() => _history[code] = const []);
    }
  }

  void _select(String code) {
    setState(() => _selected = code);
    if (code != 'all' && !_history.containsKey(code)) _loadHistory(code);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(Icons.currency_bitcoin, color: Color(0xFFF7931A)),
            SizedBox(width: 8),
            Flexible(child: Text('BTC Forecast', overflow: TextOverflow.ellipsis)),
          ],
        ),
        actions: [
          IconButton(tooltip: 'Refresh', icon: const Icon(Icons.refresh), onPressed: _loading ? null : _load),
        ],
      ),
      body: _body(),
    );
  }

  Widget _body() {
    final error = _error;
    if (_data == null && _loading) return const Center(child: CircularProgressIndicator());
    if (_data == null && error != null) {
      if (error.isTraining) return TrainingView(message: error.message, log: error.log);
      return _ErrorView(message: error.message, onRetry: _load);
    }
    final data = _data!;
    return LayoutBuilder(builder: (context, box) {
      final width = box.maxWidth.clamp(0.0, 1200.0).toDouble();
      final pad = box.maxWidth < 600 ? 12.0 : 24.0;
      final inner = width - (box.maxWidth > 1200 ? 0 : 2 * pad);
      return SingleChildScrollView(
        padding: EdgeInsets.symmetric(vertical: 16, horizontal: pad),
        child: Center(
          child: SizedBox(
            width: inner,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (error != null) _Banner('Could not refresh: ${error.message}', Icons.cloud_off),
                _Header(data: data),
                const SizedBox(height: 16),
                Align(
                  alignment: Alignment.centerLeft,
                  child: SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: SegmentedButton<String>(
                      segments: [
                        for (final e in horizonButtons.entries) ButtonSegment(value: e.key, label: Text(e.value)),
                      ],
                      selected: {_selected},
                      showSelectedIcon: false,
                      onSelectionChanged: (s) => _select(s.first),
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                if (_selected == 'all') _grid(data, inner) else _detail(data),
                const SizedBox(height: 16),
                if (data.timeframes.isNotEmpty) ...[
                  TimeframesSection(data: data),
                  const SizedBox(height: 16),
                ],
                SectionCard(
                  title: 'BTC/USDT, last 7 days',
                  subtitle: 'Hourly closes (your local time)',
                  child: PriceChart(points: _prices),
                ),
                const SizedBox(height: 16),
                if (data.indicators.isNotEmpty) IndicatorsSection(indicators: data.indicators),
                const SizedBox(height: 16),
                if (_record.isNotEmpty) TrackRecordSection(items: _record),
                const SizedBox(height: 24),
                Text(
                  'Probabilities are estimates of statistical models trained on past Binance data, for research '
                  'and education. They are not financial advice: even a 60% forecast is wrong 4 times out of 10.',
                  textAlign: TextAlign.center,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(color: mutedColor),
                ),
                const SizedBox(height: 16),
              ],
            ),
          ),
        ),
      );
    });
  }

  Widget _grid(ForecastResponse data, double width) {
    final cols = width > 1000 ? 4 : (width > 520 ? 2 : 1);
    const gap = 12.0;
    final cardWidth = (width - gap * (cols - 1)) / cols - 0.5;
    final ok = data.forecasts.where((f) => f.isOk).toList();
    final ups = ok.where((f) => f.isUp).length;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (ok.isNotEmpty)
          Padding(
            padding: const EdgeInsets.only(bottom: 12),
            child: Text(
              '$ups of ${ok.length} horizons lean UP, ${ok.length - ups} lean DOWN',
              style: Theme.of(context).textTheme.titleSmall,
            ),
          ),
        Wrap(
          spacing: gap,
          runSpacing: gap,
          children: [
            for (final f in data.forecasts)
              SizedBox(
                width: cardWidth,
                child: ForecastCard(item: f, onTap: () => _select(f.horizon)),
              ),
          ],
        ),
      ],
    );
  }

  Widget _detail(ForecastResponse data) {
    final item = data.byHorizon(_selected);
    if (item == null) return const Text('This horizon is not available.');
    TrackRecordItem? rec;
    for (final r in _record) {
      if (r.horizon == _selected) rec = r;
    }
    return HorizonDetail(item: item, record: rec, history: _history[_selected]);
  }
}

class _Header extends StatelessWidget {
  final ForecastResponse data;

  const _Header({required this.data});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final now = data.priceNow;
    final change = now == null || data.baseClose == 0 ? null : now / data.baseClose - 1;
    return Card(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16), side: const BorderSide(color: Colors.white10)),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Wrap(
              crossAxisAlignment: WrapCrossAlignment.end,
              spacing: 16,
              runSpacing: 8,
              children: [
                Text(price(now ?? data.baseClose),
                    style: theme.textTheme.headlineMedium?.copyWith(fontWeight: FontWeight.w700)),
                if (change != null)
                  Text('${signedPct(change)} since the ${timeOnly(data.baseCloseTime)} close',
                      style: theme.textTheme.bodyMedium?.copyWith(color: directionColor(change >= 0))),
              ],
            ),
            if (data.regime != null) ...[
              const SizedBox(height: 10),
              _RegimeBadge(regime: data.regime!),
            ],
            const SizedBox(height: 6),
            Text(
              'Forecasts from the ${dateTime(data.baseCloseTime)} close at ${price(data.baseClose)}. '
              'Each shows the chance BTC will be higher (UP) or lower (DOWN) than that close. '
              'Updated ${timeOnly(data.generatedAt)}.',
              style: theme.textTheme.bodySmall?.copyWith(color: mutedColor),
            ),
            if (data.minutesSinceClose > 5 && data.minutesSinceClose < 60) ...[
              const SizedBox(height: 10),
              _Banner(
                '${data.minutesSinceClose.round()} minutes since the candle closed: part of the 1-hour forecast '
                'period has already passed. The next fresh forecast comes at '
                '${timeOnly(data.baseCloseTime.add(const Duration(hours: 1)))}.',
                Icons.schedule,
              ),
            ],
            if (data.dataIsStale) ...[
              const SizedBox(height: 10),
              const _Banner('Market data is not up to date (Binance unreachable?). Showing the latest stored forecast.',
                  Icons.warning_amber),
            ],
          ],
        ),
      ),
    );
  }
}

class _Banner extends StatelessWidget {
  final String text;
  final IconData icon;

  const _Banner(this.text, this.icon);

  @override
  Widget build(BuildContext context) {
    return Container(
      margin: const EdgeInsets.only(bottom: 4),
      padding: const EdgeInsets.all(10),
      decoration: BoxDecoration(
        color: const Color(0xFFF59E0B).withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(10),
      ),
      child: Row(
        children: [
          Icon(icon, size: 18, color: const Color(0xFFF59E0B)),
          const SizedBox(width: 8),
          Expanded(child: Text(text, style: Theme.of(context).textTheme.bodySmall)),
        ],
      ),
    );
  }
}

class _ErrorView extends StatelessWidget {
  final String message;
  final VoidCallback onRetry;

  const _ErrorView({required this.message, required this.onRetry});

  @override
  Widget build(BuildContext context) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const Icon(Icons.cloud_off, size: 40, color: mutedColor),
            const SizedBox(height: 12),
            Text(message, textAlign: TextAlign.center),
            const SizedBox(height: 16),
            FilledButton(onPressed: onRetry, child: const Text('Try again')),
          ],
        ),
      ),
    );
  }
}


class _RegimeBadge extends StatelessWidget {
  final MarketRegime regime;

  const _RegimeBadge({required this.regime});

  static const _explain = {
    'trend up': 'price is moving steadily up',
    'trend down': 'price is moving steadily down',
    'range': 'price moves a lot but goes nowhere',
    'mixed': 'no clear trend or range',
  };

  @override
  Widget build(BuildContext context) {
    final color = regimeColor(regime.label);
    final details = <String>[
      if (_explain[regime.label] != null) _explain[regime.label]!,
      if (regime.efficiency != null) '7-day efficiency ${regime.efficiency!.toStringAsFixed(2)}',
      if (regime.adx != null) 'trend strength ${regime.adx!.round()}',
    ];
    return Wrap(
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: 10,
      runSpacing: 6,
      children: [
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
          decoration: BoxDecoration(
            color: color.withValues(alpha: 0.15),
            borderRadius: BorderRadius.circular(20),
            border: Border.all(color: color.withValues(alpha: 0.7)),
          ),
          child: Text('Market: ${regime.label}', style: TextStyle(color: color, fontWeight: FontWeight.w600)),
        ),
        Text(details.join(' · '), style: Theme.of(context).textTheme.bodySmall?.copyWith(color: mutedColor)),
      ],
    );
  }
}
