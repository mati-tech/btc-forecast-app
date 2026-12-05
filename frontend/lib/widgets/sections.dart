import 'package:flutter/material.dart';

import '../format.dart';
import '../models.dart';
import 'forecast_card.dart';

/// Card with a title, used for every section of the dashboard.
class SectionCard extends StatelessWidget {
  final String title;
  final String? subtitle;
  final Widget child;
  final Widget? trailing;

  const SectionCard({super.key, required this.title, required this.child, this.subtitle, this.trailing});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16), side: const BorderSide(color: Colors.white10)),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(title, style: theme.textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600)),
                ),
                if (trailing != null) trailing!,
              ],
            ),
            if (subtitle != null) ...[
              const SizedBox(height: 4),
              Text(subtitle!, style: theme.textTheme.bodySmall?.copyWith(color: mutedColor)),
            ],
            const SizedBox(height: 12),
            child,
          ],
        ),
      ),
    );
  }
}

class IndicatorsSection extends StatelessWidget {
  final List<Indicator> indicators;

  const IndicatorsSection({super.key, required this.indicators});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return SectionCard(
      title: 'Market indicators',
      subtitle: 'What the models see at the last close',
      child: Column(
        children: [
          for (final ind in indicators)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 6),
              child: Row(
                children: [
                  Expanded(flex: 5, child: Text(ind.name, style: theme.textTheme.bodyMedium)),
                  Expanded(
                    flex: 4,
                    child: Text(ind.value,
                        textAlign: TextAlign.right,
                        style: theme.textTheme.bodyMedium?.copyWith(fontFeatures: const [FontFeature.tabularFigures()])),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    flex: 4,
                    child: Text(ind.reading, style: theme.textTheme.bodySmall?.copyWith(color: mutedColor)),
                  ),
                ],
              ),
            ),
        ],
      ),
    );
  }
}

class TrackRecordSection extends StatelessWidget {
  final List<TrackRecordItem> items;

  const TrackRecordSection({super.key, required this.items});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final head = theme.textTheme.bodySmall?.copyWith(color: mutedColor);
    return SectionCard(
      title: 'Live track record',
      subtitle: 'Forecasts this server made, checked once the outcome was known. '
          'Judge a horizon only after 100+ scored forecasts.',
      child: Table(
        columnWidths: const {0: FlexColumnWidth(3), 1: FlexColumnWidth(2), 2: FlexColumnWidth(2), 3: FlexColumnWidth(3)},
        children: [
          TableRow(children: [
            Text('Horizon', style: head),
            Text('Scored', style: head),
            Text('Right', style: head),
            Text('Confident right', style: head),
          ]),
          for (final r in items)
            TableRow(children: [
              Padding(padding: const EdgeInsets.symmetric(vertical: 6), child: Text(r.label)),
              Padding(padding: const EdgeInsets.symmetric(vertical: 6), child: Text('${r.scored}')),
              Padding(padding: const EdgeInsets.symmetric(vertical: 6), child: Text(pct(r.accuracy))),
              Padding(
                padding: const EdgeInsets.symmetric(vertical: 6),
                child: Text(r.confidentScored == 0 ? '–' : '${pct(r.confidentAccuracy)} of ${r.confidentScored}'),
              ),
            ]),
        ],
      ),
    );
  }
}

/// Everything about one horizon: the forecast, how it was tested, and its recent history.
class HorizonDetail extends StatelessWidget {
  final ForecastItem item;
  final TrackRecordItem? record;
  final List<HistoryItem>? history;

  const HorizonDetail({super.key, required this.item, this.record, this.history});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final test = item.test;
    final rows = <List<String>>[
      if (item.model != null) ['Model', '${item.model}${item.modelSource == 'colab' ? ' (from Colab)' : ''}'],
      if (item.trainedUntil != null) ['Trained on data up to', dateTime(item.trainedUntil!)],
      if (item.threshold != null) ['Confident when UP or DOWN ≥', pct(0.5 + item.threshold!)],
      if (test?.accuracy != null) ['Test accuracy (all periods)', '${pct(test!.accuracy)} ± ${pct(test.ci95)}'],
      if (test?.confidentAccuracy != null)
        ['Test accuracy (confident only)', '${pct(test!.confidentAccuracy)} ± ${pct(test.confidentCi95)}'],
      if (test?.coverage != null) ['Share of time confident', pct(test!.coverage, digits: 0)],
      if (test?.priorAccuracy != null) ['Baseline (always majority)', pct(test!.priorAccuracy)],
      if (test != null) ['Beats the baseline (DM test)', test.beatsPrior ? 'Yes (p < 0.05)' : 'Not proven'],
      if (test?.independentPeriods != null) ['Independent test periods', test!.independentPeriods!.toStringAsFixed(0)],
      if (test?.gatedAccuracy != null)
        ['Confident calls outside blocked regimes', '${pct(test!.gatedAccuracy)} ± ${pct(test.gatedCi95)}'],
      if (item.featureSet != null)
        ['Features', item.featureSet == 'v4' ? 'v4: with regimes and timeframes' : 'v3: v4 features did not help here'],
      if (item.regime != null) ['Market regime now', item.regime!],
      ['No signal in', item.blockedRegimes.isEmpty ? 'none (reliable in every regime)' : item.blockedRegimes.join(', ')],
      if (record != null) ['Live: right so far', record!.scored == 0 ? 'no scored forecasts yet' : '${pct(record!.accuracy)} of ${record!.scored}'],
    ];
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ForecastCard(item: item),
        const SizedBox(height: 12),
        SectionCard(
          title: 'How reliable is the ${item.label} forecast?',
          subtitle: 'The probability is the chance that BTC at ${dateTime(item.targetTime)} is above the last close. '
              'Accuracy comes from walk-forward testing on past data the model never saw.',
          child: Column(
            children: [
              for (final r in rows)
                Padding(
                  padding: const EdgeInsets.symmetric(vertical: 5),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Expanded(
                        flex: 3,
                        child: Text(r[0], style: theme.textTheme.bodyMedium?.copyWith(color: mutedColor)),
                      ),
                      const SizedBox(width: 8),
                      Expanded(
                        flex: 2,
                        child: Text(r[1], textAlign: TextAlign.right, style: theme.textTheme.bodyMedium),
                      ),
                    ],
                  ),
                ),
            ],
          ),
        ),
        if (test != null && test.byRegime.isNotEmpty) ...[
          const SizedBox(height: 12),
          RegimeSection(item: item, stats: test.byRegime),
        ],
        const SizedBox(height: 12),
        SectionCard(
          title: 'Recent ${item.label} forecasts',
          child: history == null
              ? const Padding(padding: EdgeInsets.all(12), child: Center(child: CircularProgressIndicator()))
              : history!.isEmpty
                  ? const Text('No forecasts recorded yet.')
                  : Column(children: [for (final h in history!) _HistoryRow(h)]),
        ),
      ],
    );
  }
}

class _HistoryRow extends StatelessWidget {
  final HistoryItem h;

  const _HistoryRow(this.h);

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final color = directionColor(h.predictedUp);
    final Widget result;
    if (h.correct == null) {
      result = Text('pending', style: theme.textTheme.bodySmall?.copyWith(color: mutedColor));
    } else {
      result = Icon(h.correct! ? Icons.check_circle : Icons.cancel, size: 18, color: h.correct! ? upColor : downColor);
    }
    final p = h.predictedUp ? h.pUp : 1 - h.pUp;
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Row(
        children: [
          Expanded(
            flex: 4,
            child: Text('${dateTime(h.baseCloseTime)} → '
                '${h.targetTime.day == h.baseCloseTime.day ? timeOnly(h.targetTime) : dateTime(h.targetTime)}'),
          ),
          Expanded(
            flex: 3,
            child: Text('${h.predictedUp ? 'UP' : 'DOWN'} ${pct(p)}', style: TextStyle(color: color)),
          ),
          Expanded(
            flex: 3,
            child: Text(
              h.outcomeClose == null ? '–' : signedPct(h.outcomeClose! / h.baseClose - 1),
              style: theme.textTheme.bodySmall,
            ),
          ),
          SizedBox(width: 72, child: Align(alignment: Alignment.centerRight, child: result)),
        ],
      ),
    );
  }
}

/// Shown while the server trains its first models.
class TrainingView extends StatelessWidget {
  final String message;
  final List<String> log;

  const TrainingView({super.key, required this.message, required this.log});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 560),
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              const CircularProgressIndicator(),
              const SizedBox(height: 20),
              Text('The server is preparing its models', style: theme.textTheme.titleLarge, textAlign: TextAlign.center),
              const SizedBox(height: 8),
              Text(
                'On the first start it downloads about two years of Binance data and trains the four models. '
                'This can take several minutes. The page checks again automatically.',
                textAlign: TextAlign.center,
                style: theme.textTheme.bodyMedium?.copyWith(color: mutedColor),
              ),
              const SizedBox(height: 16),
              Text(message, textAlign: TextAlign.center),
              if (log.isNotEmpty) ...[
                const SizedBox(height: 16),
                Container(
                  width: double.infinity,
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(color: Colors.black26, borderRadius: BorderRadius.circular(8)),
                  child: Text(log.join('\n'), style: const TextStyle(fontFamily: 'monospace', fontSize: 12)),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}


/// Test accuracy of one horizon's model in each market regime.
class RegimeSection extends StatelessWidget {
  final ForecastItem item;
  final Map<String, RegimeStats> stats;

  const RegimeSection({super.key, required this.item, required this.stats});

  static const order = ['trend up', 'trend down', 'range', 'mixed'];

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final head = theme.textTheme.bodySmall?.copyWith(color: mutedColor);
    Widget cell(String s, {Color? color, bool bold = false}) => Padding(
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Text(s, style: TextStyle(color: color, fontWeight: bold ? FontWeight.w700 : null)),
        );
    return SectionCard(
      title: 'Accuracy by market regime',
      subtitle: 'Walk-forward test of the ${item.label} model. "Confident" counts only the calls it was sure about. '
          '⛔ = no signal in that regime, because its confident calls there were not better than a coin flip on '
          'validation data.',
      child: Table(
        columnWidths: const {0: FlexColumnWidth(4), 1: FlexColumnWidth(2), 2: FlexColumnWidth(2), 3: FlexColumnWidth(3)},
        children: [
          TableRow(children: [
            Text('Regime', style: head),
            Text('Time', style: head),
            Text('Right', style: head),
            Text('Confident right', style: head),
          ]),
          for (final r in order)
            if (stats[r] != null)
              TableRow(children: [
                cell('${item.blockedRegimes.contains(r) ? '⛔ ' : ''}$r${r == item.regime ? '  ← now' : ''}',
                    color: regimeColor(r), bold: r == item.regime),
                cell(pct(stats[r]!.share, digits: 0)),
                cell(pct(stats[r]!.accuracy)),
                cell(stats[r]!.confidentN == 0
                    ? '–'
                    : '${pct(stats[r]!.confidentAccuracy)} of ${stats[r]!.confidentN}'),
              ]),
        ],
      ),
    );
  }
}

/// Top-down picture: trend on 1h, 4h, 1d and 1w candles and how many signals agree.
class TimeframesSection extends StatelessWidget {
  final ForecastResponse data;

  const TimeframesSection({super.key, required this.data});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final up = data.agreementUp;
    final levels = <String>[
      if (data.distMa50d != null) '${signedPct(data.distMa50d!, digits: 1)} from the 50-day average',
      if (data.distMa200d != null) '${signedPct(data.distMa200d!, digits: 1)} from the 200-day average',
      if (data.rangePos30d != null) 'at ${pct(data.rangePos30d, digits: 0)} of its 30-day range',
    ];
    return SectionCard(
      title: 'Timeframes, top-down',
      subtitle: 'Trend (fast vs slow average) on 1-hour, 4-hour, daily and weekly candles. Agreement counts these '
          'four trends plus price above the 50- and 200-day averages.',
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          for (final r in data.timeframes)
            Padding(
              padding: const EdgeInsets.symmetric(vertical: 6),
              child: Row(
                children: [
                  Expanded(flex: 3, child: Text(r.timeframe)),
                  Expanded(
                    flex: 3,
                    child: Row(
                      children: [
                        Icon(r.up ? Icons.arrow_upward : Icons.arrow_downward, size: 16, color: directionColor(r.up)),
                        const SizedBox(width: 4),
                        Flexible(child: Text(r.up ? 'up' : 'down', style: TextStyle(color: directionColor(r.up)))),
                      ],
                    ),
                  ),
                  Expanded(flex: 3, child: Text(signedPct(r.change), textAlign: TextAlign.right)),
                  Expanded(
                    flex: 4,
                    child: Text(
                      'RSI ${r.rsi.round()}${r.rsi > 70 ? ' high' : r.rsi < 30 ? ' low' : ''}',
                      textAlign: TextAlign.right,
                      style: theme.textTheme.bodySmall?.copyWith(color: mutedColor),
                    ),
                  ),
                ],
              ),
            ),
          if (up != null) ...[
            const SizedBox(height: 10),
            Row(
              children: [
                for (var i = 0; i < data.agreementTotal; i++)
                  Expanded(
                    child: Container(
                      height: 8,
                      margin: const EdgeInsets.symmetric(horizontal: 2),
                      decoration: BoxDecoration(
                        color: i < up ? upColor : downColor.withValues(alpha: 0.7),
                        borderRadius: BorderRadius.circular(4),
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: 6),
            Text('$up of ${data.agreementTotal} signals point up', style: theme.textTheme.bodyMedium),
          ],
          if (levels.isNotEmpty) ...[
            const SizedBox(height: 6),
            Text('Price is ${levels.join(', ')}.', style: theme.textTheme.bodySmall?.copyWith(color: mutedColor)),
          ],
        ],
      ),
    );
  }
}
