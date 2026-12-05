import 'package:flutter/material.dart';

const upColor = Color(0xFF22C55E);
const downColor = Color(0xFFEF4444);
const mutedColor = Color(0xFF9AA3AF);
const warnColor = Color(0xFFF59E0B);

/// Colour of a market regime label.
Color regimeColor(String? regime) => switch (regime) {
      'trend up' => upColor,
      'trend down' => downColor,
      'range' => const Color(0xFF60A5FA),
      _ => mutedColor,
    };

String pct(double? v, {int digits = 1}) => v == null ? '–' : '${(v * 100).toStringAsFixed(digits)}%';

String signedPct(double v, {int digits = 2}) => '${v >= 0 ? '+' : ''}${(v * 100).toStringAsFixed(digits)}%';

String price(double? v) {
  if (v == null) return '–';
  final whole = v.truncate().toString();
  final buf = StringBuffer();
  for (var i = 0; i < whole.length; i++) {
    if (i > 0 && (whole.length - i) % 3 == 0) buf.write(',');
    buf.write(whole[i]);
  }
  final cents = ((v - v.truncate()) * 100).round().clamp(0, 99).toInt().toString().padLeft(2, '0');
  return '\$$buf.$cents';
}

String two(int n) => n.toString().padLeft(2, '0');

const _months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/// "28 Nov 14:00" in the viewer's local time.
String dateTime(DateTime t) => '${t.day} ${_months[t.month - 1]} ${two(t.hour)}:${two(t.minute)}';

String timeOnly(DateTime t) => '${two(t.hour)}:${two(t.minute)}';

Color directionColor(bool up) => up ? upColor : downColor;
