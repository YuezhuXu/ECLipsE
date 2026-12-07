function [Lip, info] = resnn_mark_failure(info, stage, reason)
%RESNN_MARK_FAILURE Apply the common failed-result fields.

Lip = NaN;
info.status = 'failed';
info.valid = false;
info.failure_stage = stage;
info.failure_reason = reason;
info.Lip = Lip;
end
