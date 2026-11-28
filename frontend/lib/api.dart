import 'dart:convert';

import 'package:http/http.dart' as http;

import 'models.dart';

/// Thrown when the server answers with an error. For a server that is still training its
/// first model, [status] is 'training' or 'not_ready' and [log] holds its progress.
class ApiException implements Exception {
  final int statusCode;
  final String status;
  final String message;
  final List<String> log;

  const ApiException(this.statusCode, this.status, this.message, [this.log = const []]);

  bool get isTraining => status == 'training' || status == 'not_ready';

  @override
  String toString() => message;
}

abstract class ApiClient {
  Future<ForecastResponse> forecasts();
  Future<List<PricePoint>> prices({int hours = 168});
  Future<List<HistoryItem>> history({String? horizon, int limit = 30});
  Future<List<TrackRecordItem>> trackRecord();
}

/// Talks to the FastAPI server. By default the server is the same origin the page was
/// loaded from (the server also hosts this web app). For development, run with
/// `flutter run -d chrome --dart-define=API_BASE_URL=http://localhost:8000`.
class HttpApiClient implements ApiClient {
  final String baseUrl;
  final http.Client _client;

  HttpApiClient({String? baseUrl, http.Client? client})
      : baseUrl = baseUrl ?? _defaultBaseUrl(),
        _client = client ?? http.Client();

  static String _defaultBaseUrl() {
    const fromEnv = String.fromEnvironment('API_BASE_URL');
    if (fromEnv.isNotEmpty) return fromEnv;
    return Uri.base.origin;
  }

  Future<dynamic> _get(String path, [Map<String, String>? query]) async {
    final uri = Uri.parse('$baseUrl$path').replace(queryParameters: query);
    final http.Response res;
    try {
      res = await _client.get(uri).timeout(const Duration(seconds: 90));
    } catch (e) {
      throw ApiException(0, 'network', 'Cannot reach the server ($e)');
    }
    final body = res.body.isEmpty ? null : jsonDecode(utf8.decode(res.bodyBytes));
    if (res.statusCode == 200) return body;
    final detail = body is Map ? body['detail'] : null;
    if (detail is Map) {
      throw ApiException(
        res.statusCode,
        detail['status'] as String? ?? 'error',
        detail['message'] as String? ?? 'Server error ${res.statusCode}',
        (detail['log'] as List? ?? []).map((e) => e.toString()).toList(),
      );
    }
    throw ApiException(res.statusCode, 'error', detail?.toString() ?? 'Server error ${res.statusCode}');
  }

  @override
  Future<ForecastResponse> forecasts() async =>
      ForecastResponse.fromJson(await _get('/api/forecast') as Map<String, dynamic>);

  @override
  Future<List<PricePoint>> prices({int hours = 168}) async {
    final list = await _get('/api/prices', {'hours': '$hours'}) as List;
    return list.map((e) => PricePoint.fromJson(e as Map<String, dynamic>)).toList();
  }

  @override
  Future<List<HistoryItem>> history({String? horizon, int limit = 30}) async {
    final query = {'limit': '$limit', if (horizon != null) 'horizon': horizon};
    final list = await _get('/api/history', query) as List;
    return list.map((e) => HistoryItem.fromJson(e as Map<String, dynamic>)).toList();
  }

  @override
  Future<List<TrackRecordItem>> trackRecord() async {
    final list = await _get('/api/track-record') as List;
    return list.map((e) => TrackRecordItem.fromJson(e as Map<String, dynamic>)).toList();
  }
}
