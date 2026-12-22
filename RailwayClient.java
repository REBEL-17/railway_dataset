
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;

public class RailwayClient {

    public static void main(String[] args) {

        try {
            String json = """
                {
                    "previous_delay": 15,
                    "weather": "Fog",
                    "time": "Morning",
                    "day": "Wednesday"
                }
                """;

            HttpClient client = HttpClient.newHttpClient();

            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create("http://127.0.0.1:5000/predict"))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(json))
                    .build();

            HttpResponse<String> response = client.send(
                    request,
                    HttpResponse.BodyHandlers.ofString()
            );

            String result = response.body();

            String delay = result.replaceAll(
                    "(?s).*\"predicted_delay\"\\s*:\\s*([^,}]+).*", "$1"
            ).trim();

            String priority = result.replaceAll(
                    "(?s).*\"priority\"\\s*:\\s*\"([^\"]+)\".*", "$1"
            );

            String suggestion = result.replaceAll(
                    "(?s).*\"suggestion\"\\s*:\\s*\"([^\"]+)\".*", "$1"
            );

            System.out.println("\n===== RAILWAY DELAY PREDICTION =====");
            System.out.println("Predicted Delay : " + delay + " minutes");
            System.out.println("Priority        : " + priority);
            System.out.println("Suggestion      : " + suggestion);
            System.out.println("===================================");

        } catch (Exception e) {
            System.out.println("Error connecting to Python API:");
            e.printStackTrace();
        }
    }
}
