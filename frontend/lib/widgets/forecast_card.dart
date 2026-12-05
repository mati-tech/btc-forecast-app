import 'package:flutter/material.dart';

import '../format.dart';
import '../models.dart';

/// Horizontal bar: green part = P(up), red part = P(down), with the 50% mark.
class ProbabilityBar extends StatelessWidget {
  final double pUp;
  final double height;

  const ProbabilityBar({super.key, required this.pUp, this.height = 10});

  @override
  Widget build(BuildContext context) {
    final up = (pUp * 1000).round().clamp(1, 999).toInt();
    return SizedBox(
      height: height,
      child: Stack(
        children: [
          ClipRRect(
            borderRadius: BorderRadius.circular(height / 2),
            child: Row(
              children: [
                Expanded(flex: up, child: Container(color: upColor)),
                Expanded(flex: 1000 - up, child: Container(color: downColor)),
              ],
            ),
          ),
          Align(
            alignment: Alignment.center,
            child: Container(width: 2, color: Colors.white70),
          ),
        ],
      ),
    );
  }
}

class ForecastCard extends StatelessWidget {
  final ForecastItem item;
  final VoidCallback? onTap;
  final bool selected;

  const ForecastCard({super.key, required this.item, this.onTap, this.selected = false});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(16),
        side: BorderSide(color: selected ? theme.colorScheme.primary : Colors.white10, width: selected ? 2 : 1),
      ),
      child: InkWell(
        borderRadius: BorderRadius.circular(16),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: item.isOk ? _ok(theme) : _notOk(theme),
        ),
      ),
    );
  }

  Widget _header(ThemeData theme) => Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(item.label, style: theme.textTheme.titleMedium?.copyWith(fontWeight: FontWeight.w600)),
          const SizedBox(height: 2),
          Text('until ${dateTime(item.targetTime)}', style: theme.textTheme.bodySmall?.copyWith(color: mutedColor)),
        ],
      );

  Widget _ok(ThemeData theme) {
    // When the model gives no signal in this regime, show the lean in grey.
    final color = item.noSignal ? mutedColor : directionColor(item.isUp);
    final test = item.test;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        _header(theme),
        const SizedBox(height: 12),
        FittedBox(
          fit: BoxFit.scaleDown,
          alignment: Alignment.centerLeft,
          child: Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            Icon(item.isUp ? Icons.trending_up : Icons.trending_down, color: color, size: 30),
            const SizedBox(width: 8),
            Text(item.isUp ? 'UP' : 'DOWN',
                style: theme.textTheme.headlineSmall?.copyWith(color: color, fontWeight: FontWeight.w700)),
            const SizedBox(width: 8),
            Text(pct(item.confidence),
                style: theme.textTheme.headlineSmall?.copyWith(color: color, fontWeight: FontWeight.w700)),
          ],
        ),
        ),
        const SizedBox(height: 10),
        ProbabilityBar(pUp: item.pUp!),
        const SizedBox(height: 6),
        Row(
          children: [
            Expanded(
              child: Text('UP ${pct(item.pUp)}', style: theme.textTheme.bodySmall?.copyWith(color: upColor)),
            ),
            Expanded(
              child: Text('DOWN ${pct(item.pDown)}',
                  textAlign: TextAlign.right, style: theme.textTheme.bodySmall?.copyWith(color: downColor)),
            ),
          ],
        ),
        const SizedBox(height: 10),
        Wrap(
          spacing: 6,
          runSpacing: 6,
          children: [
            if (item.noSignal)
              _Chip(text: 'No signal: ${item.regime ?? 'regime'}', color: warnColor, icon: Icons.block)
            else
              _Chip(
                text: item.confident ? 'Confident' : 'Weak signal',
                color: item.confident ? theme.colorScheme.primary : mutedColor,
                icon: item.confident ? Icons.verified : Icons.radio_button_unchecked,
              ),
            _Chip(text: item.strength ?? '', color: mutedColor),
          ],
        ),
        if (test?.accuracy != null) ...[
          const SizedBox(height: 10),
          Text(
              test!.gatedAccuracy != null
                  ? 'Test accuracy ${pct(test.accuracy)} ± ${pct(test.ci95)} · confident ${pct(test.gatedAccuracy)}'
                  : 'Test accuracy ${pct(test.accuracy)} ± ${pct(test.ci95)}',
              style: theme.textTheme.bodySmall?.copyWith(color: mutedColor)),
        ],
      ],
    );
  }

  Widget _notOk(ThemeData theme) => Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          _header(theme),
          const SizedBox(height: 16),
          Text(item.status == 'not_trained' ? 'Model not trained yet' : 'Forecast unavailable',
              style: theme.textTheme.titleMedium),
          if (item.error != null) ...[
            const SizedBox(height: 6),
            Text(item.error!, style: theme.textTheme.bodySmall?.copyWith(color: mutedColor)),
          ],
        ],
      );
}

class _Chip extends StatelessWidget {
  final String text;
  final Color color;
  final IconData? icon;

  const _Chip({required this.text, required this.color, this.icon});

  @override
  Widget build(BuildContext context) {
    if (text.isEmpty) return const SizedBox.shrink();
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 4),
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: color.withValues(alpha: 0.6)),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (icon != null) ...[Icon(icon, size: 14, color: color), const SizedBox(width: 4)],
          Flexible(child: Text(text, overflow: TextOverflow.ellipsis, style: TextStyle(fontSize: 12, color: color))),
        ],
      ),
    );
  }
}
