package recorder_test

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"cdr.dev/slog/v3"
	"cdr.dev/slog/v3/sloggers/slogjson"
	aibcontext "github.com/coder/coder/v2/aibridge/context"
	"github.com/coder/coder/v2/aibridge/recorder"
)

func TestLogRecorderStructuredOmitsContextFields(t *testing.T) {
	t.Parallel()
	const (
		recordID     = "record-interception"
		contextID    = "context-interception"
		contextValue = "context-value"
	)
	for _, tc := range []struct {
		name   string
		record func(context.Context, *recorder.LogRecorder) error
	}{
		{
			name: "InterceptionStart",
			record: func(ctx context.Context, rec *recorder.LogRecorder) error {
				return rec.RecordInterception(ctx, &recorder.InterceptionRecord{ID: recordID})
			},
		},
		{
			name: "InterceptionEnd",
			record: func(ctx context.Context, rec *recorder.LogRecorder) error {
				return rec.RecordInterceptionEnded(ctx, &recorder.InterceptionRecordEnded{ID: recordID})
			},
		},
		{
			name: "PromptUsage",
			record: func(ctx context.Context, rec *recorder.LogRecorder) error {
				return rec.RecordPromptUsage(ctx, &recorder.PromptUsageRecord{InterceptionID: recordID})
			},
		},
		{
			name: "TokenUsage",
			record: func(ctx context.Context, rec *recorder.LogRecorder) error {
				return rec.RecordTokenUsage(ctx, &recorder.TokenUsageRecord{InterceptionID: recordID})
			},
		},
		{
			name: "ToolUsage",
			record: func(ctx context.Context, rec *recorder.LogRecorder) error {
				return rec.RecordToolUsage(ctx, &recorder.ToolUsageRecord{InterceptionID: recordID})
			},
		},
		{
			name: "ModelThought",
			record: func(ctx context.Context, rec *recorder.LogRecorder) error {
				return rec.RecordModelThought(ctx, &recorder.ModelThoughtRecord{InterceptionID: recordID})
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var logs bytes.Buffer
			// The default Info level keeps only the structured line and drops
			// the Debug line logged after a successful record.
			rec := recorder.NewLogRecorder(slog.Make(slogjson.Sink(&logs)), true, nil)
			// RecordInterception logs the actor's API key ID.
			ctx := aibcontext.AsActor(t.Context(), aibcontext.Actor{APIKeyID: "api-key"})
			ctx = slog.With(ctx,
				slog.F("interception_id", contextID),
				slog.F("context_field", contextValue),
			)
			require.NoError(t, tc.record(ctx, rec))

			lines := strings.Split(strings.TrimSpace(logs.String()), "\n")
			require.Len(t, lines, 1)
			line := lines[0]
			require.Contains(t, line, recorder.InterceptionLogMarker)
			require.Contains(t, line, recordID)
			require.NotContains(t, line, contextID)
			require.NotContains(t, line, contextValue)
		})
	}
}
