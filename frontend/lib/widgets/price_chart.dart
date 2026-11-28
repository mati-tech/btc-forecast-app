import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../format.dart';
import '../models.dart';

/// Simple line chart of hourly closes, drawn without extra packages.
class PriceChart extends StatelessWidget {
  final List<PricePoint> points;
  final double height;

  const PriceChart({super.key, required this.points, this.height = 220});

  @override
  Widget build(BuildContext context) {
    if (points.length < 2) {
      return SizedBox(height: height, child: const Center(child: Text('No price data yet')));
    }
    final up = points.last.close >= points.first.close;
    return SizedBox(
      height: height,
      width: double.infinity,
      child: CustomPaint(painter: _ChartPainter(points, directionColor(up))),
    );
  }
}

class _ChartPainter extends CustomPainter {
  final List<PricePoint> points;
  final Color color;

  _ChartPainter(this.points, this.color);

  static const _labelStyle = TextStyle(color: mutedColor, fontSize: 11);

  @override
  void paint(Canvas canvas, Size size) {
    const left = 4.0, right = 72.0, top = 8.0, bottom = 22.0;
    final w = size.width - left - right, h = size.height - top - bottom;
    if (w <= 0 || h <= 0) return;

    final closes = points.map((p) => p.close).toList();
    var lo = closes.reduce(math.min), hi = closes.reduce(math.max);
    if (hi - lo < 1e-9) {
      hi += 1;
      lo -= 1;
    }
    final pad = (hi - lo) * 0.08;
    lo -= pad;
    hi += pad;

    Offset at(int i) => Offset(left + w * i / (points.length - 1), top + h * (1 - (closes[i] - lo) / (hi - lo)));

    // grid + price labels
    final grid = Paint()
      ..color = Colors.white10
      ..strokeWidth = 1;
    for (var k = 0; k <= 4; k++) {
      final y = top + h * k / 4;
      canvas.drawLine(Offset(left, y), Offset(left + w, y), grid);
      _text(canvas, price(hi - (hi - lo) * k / 4).split('.').first, Offset(left + w + 6, y - 7));
    }

    // area + line
    final line = Path()..moveTo(at(0).dx, at(0).dy);
    for (var i = 1; i < points.length; i++) {
      line.lineTo(at(i).dx, at(i).dy);
    }
    final area = Path.from(line)
      ..lineTo(left + w, top + h)
      ..lineTo(left, top + h)
      ..close();
    canvas.drawPath(
      area,
      Paint()
        ..shader = LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [color.withValues(alpha: 0.25), color.withValues(alpha: 0.0)],
        ).createShader(Rect.fromLTWH(left, top, w, h)),
    );
    canvas.drawPath(
      line,
      Paint()
        ..color = color
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2
        ..strokeJoin = StrokeJoin.round,
    );
    canvas.drawCircle(at(points.length - 1), 4, Paint()..color = color);

    // time labels: first, middle, last
    for (final i in [0, points.length ~/ 2, points.length - 1]) {
      final t = points[i].time;
      final label = '${t.day}.${two(t.month)} ${two(t.hour)}:00';
      final dx = (left + w * i / (points.length - 1) - 30).clamp(0.0, math.max(0.0, size.width - 70)).toDouble();
      _text(canvas, label, Offset(dx, top + h + 6));
    }
  }

  void _text(Canvas canvas, String s, Offset at) {
    final tp = TextPainter(text: TextSpan(text: s, style: _labelStyle), textDirection: TextDirection.ltr)..layout();
    tp.paint(canvas, at);
  }

  @override
  bool shouldRepaint(covariant _ChartPainter old) => old.points != points || old.color != color;
}
