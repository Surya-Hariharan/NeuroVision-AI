import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { api, type PredictInput } from "@shared/routes";
import { useToast } from "@/hooks/use-toast";
import { config } from "@/lib/config";

// Helper to build full API URL
const buildApiUrl = (path: string) => `${config.apiBaseUrl}${path}`;

// Helper to log and parse safely
function parseWithLogging<T>(schema: any, data: unknown, label: string): T {
  const result = schema.safeParse(data);
  if (!result.success) {
    console.error(`[Zod] ${label} validation failed:`, result.error.format());
    throw result.error;
  }
  return result.data;
}

export function usePredict() {
  const { toast } = useToast();
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: async (data: PredictInput) => {
      const validated = api.predict.input.parse(data);
      const res = await fetch(buildApiUrl(api.predict.path), {
        method: api.predict.method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(validated),
      });

      if (!res.ok) {
        let errorMessage = "Failed to run prediction analysis";
        try {
          const errorData = await res.json();
          if (res.status === 400) {
            const parsedErr = api.predict.responses[400].parse(errorData);
            errorMessage = parsedErr.message;
          } else if (res.status === 500) {
            const parsedErr = api.predict.responses[500].parse(errorData);
            errorMessage = parsedErr.message;
          }
        } catch (e) {
          // fallback to standard text if JSON parse fails
        }
        throw new Error(errorMessage);
      }

      const responseData = await res.json();
      return parseWithLogging(
        api.predict.responses[200],
        responseData,
        "predict.response"
      );
    },
    onSuccess: () => {
      toast({
        title: "Analysis Complete",
        description: "Your imaging results are ready for review.",
      });
      queryClient.invalidateQueries({ queryKey: [api.history.path] });
    },
    onError: (error: Error) => {
      toast({
        title: "Analysis Failed",
        description: error.message,
        variant: "destructive",
      });
    },
  });
}

export function useHistory() {
  return useQuery({
    queryKey: [api.history.path],
    queryFn: async () => {
      const res = await fetch(buildApiUrl(api.history.path));
      if (!res.ok) throw new Error("Failed to fetch history");
      const data = await res.json();
      return parseWithLogging(
        api.history.responses[200],
        data,
        "history.list"
      );
    },
  });
}
